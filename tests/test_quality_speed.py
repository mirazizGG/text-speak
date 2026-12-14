"""Graph configuration and failed-worker isolation at application boundaries."""
import asyncio
import sys
import threading
import types

import pytest

from fastapi import HTTPException

from api import Settings, SpeechWorker, create_app
from engine import OmniVoiceEngine, WorkerRestartRequired, _SegmentBudgetError
from job_service import JobService
from jobs import JobStore
from test_api import API_KEY, FakeEngine
from test_engine import accelerated_engine, runtime
from test_job_service import FakeBackend, until


def test_worker_graphs_are_opt_in_and_parent_model_always_stays_eager(tmp_path, monkeypatch):
    constructed = []

    def factory(**options):
        engine = FakeEngine()
        engine.options = options
        engine.model_path = tmp_path / "resolved-tts"
        engine.asr_model_path = tmp_path / "resolved-asr"
        constructed.append(engine)
        return engine

    monkeypatch.setattr("engine.OmniVoiceEngine", factory)
    monkeypatch.setenv("TTS_ACCELERATION", "flashinfer")
    for enabled in ["0", "1"]:
        monkeypatch.setenv("TTS_FLASHINFER_GRAPHS", enabled)
        app = create_app(Settings(api_key=API_KEY, jobs_dir=tmp_path/enabled))
        try:
            assert constructed[-1].options["flashinfer_graphs"] is False
            assert app.state.worker.backend.config["flashinfer_graphs"] is (enabled == "1")
            assert app.state.worker.backend.config["num_steps"] == 32
            assert app.state.worker.backend.config["auto_download_models"] is False
            assert app.state.worker.backend.config["model_path"] == constructed[-1].model_path
            assert app.state.worker.backend.config["asr_model_path"] == constructed[-1].asr_model_path
        finally:
            app.state.jobs.close()
            app.state.admin_worker.executor.shutdown()
            app.state.worker._storage_executor.shutdown()


def test_invalid_graph_flag_fails_before_loading_or_starting_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("TTS_FLASHINFER_GRAPHS", "sometimes")
    with pytest.raises(ValueError, match="TTS_FLASHINFER_GRAPHS"):
        create_app(Settings(api_key=API_KEY, jobs_dir=tmp_path))


def test_invalid_download_flag_fails_before_loading_or_starting_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("TTS_AUTO_DOWNLOAD_MODELS", "sometimes")
    with pytest.raises(ValueError, match="TTS_AUTO_DOWNLOAD_MODELS"):
        create_app(Settings(api_key=API_KEY, jobs_dir=tmp_path))


@pytest.mark.parametrize("setting, expected", [(None, True), ("0", False), ("1", True)])
def test_idle_cpu_offload_is_configured_only_for_the_parent(tmp_path, monkeypatch, setting, expected):
    constructed = []

    def factory(**options):
        engine = FakeEngine()
        engine.model_path = tmp_path / "resolved-tts"
        engine.asr_model_path = tmp_path / "resolved-asr"
        constructed.append(options)
        return engine

    monkeypatch.setattr("engine.OmniVoiceEngine", factory)
    monkeypatch.delenv("TTS_ADMIN_IDLE_CPU_OFFLOAD", raising=False)
    if setting is not None:
        monkeypatch.setenv("TTS_ADMIN_IDLE_CPU_OFFLOAD", setting)
    app = create_app(Settings(api_key=API_KEY, jobs_dir=tmp_path))
    try:
        assert constructed[0]["admin_idle_cpu_offload"] is expected
        assert "admin_idle_cpu_offload" not in app.state.worker.backend.config
        assert app.state.worker.backend.requested_slots == 2
    finally:
        app.state.jobs.close()
        app.state.admin_worker.executor.shutdown()
        app.state.worker._storage_executor.shutdown()


def test_invalid_idle_cpu_offload_flag_fails_before_model_construction(tmp_path, monkeypatch):
    def forbidden_factory(**options):
        pytest.fail("An invalid idle offload setting must fail before model construction")

    monkeypatch.setattr("engine.OmniVoiceEngine", forbidden_factory)
    monkeypatch.setenv("TTS_ADMIN_IDLE_CPU_OFFLOAD", "sometimes")
    with pytest.raises(ValueError, match="TTS_ADMIN_IDLE_CPU_OFFLOAD"):
        create_app(Settings(api_key=API_KEY, jobs_dir=tmp_path))


def test_idle_cpu_offload_constructor_requires_a_boolean(runtime):
    with pytest.raises(ValueError, match="admin_idle_cpu_offload"):
        OmniVoiceEngine(**runtime.settings, admin_idle_cpu_offload="1")


@pytest.mark.parametrize("caller_exit", ["cancelled", "timed_out"])
def test_admin_barrier_waits_for_actual_cpu_parking_after_caller_exits(tmp_path, caller_exit):
    class ParkingEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.parking_started = threading.Event()
            self.allow_parking = threading.Event()
            self.parked = True

        def execute(self, operation, payload):
            self.parked = False
            try:
                return super().execute(operation, payload)
            finally:
                self.parking_started.set()
                if not self.allow_parking.wait(timeout=5):
                    raise RuntimeError("Simulated CPU parking was not released")
                self.parked = True

    async def scenario():
        engine = ParkingEngine()
        backend = FakeBackend(slots=2)
        original_run = backend.run

        async def run_after_parking(job):
            assert engine.parked, "Private speech started before parent CPU parking finished"
            return await original_run(job)

        backend.run = run_after_parking
        store = JobStore(tmp_path, min_free_bytes=0)
        admin = SpeechWorker(engine, Settings(api_key=API_KEY, request_timeout=0.05))
        service = JobService(engine, admin, backend, store)
        caller = admission = None
        await admin.start()
        await service.start()
        try:
            await until(lambda: service.ready or service.failed)
            assert service.ready
            caller = asyncio.create_task(service.submit_admin("design_voice", {
                "name": "Parking barrier test", "gender": "female", "instruct": "female",
            }))
            await until(engine.parking_started.is_set)
            if caller_exit == "cancelled":
                caller.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await caller
            else:
                with pytest.raises(HTTPException) as error:
                    await caller
                assert error.value.status_code == 504
            admission = asyncio.create_task(service.enqueue([
                {"text": "Queued speech", "voice": "female_1", "language": "uz"},
            ]))
            await asyncio.sleep(0.02)
            assert not admission.done()
            assert admin.busy and service.stats()["active"] == 0
            assert backend.started == [] and not engine.parked
            engine.allow_parking.set()
            await admission
            await until(lambda: store.stats()["succeeded"] == 1)
            assert backend.started == ["Queued speech"] and engine.parked
        finally:
            engine.allow_parking.set()
            pending = [task for task in (caller, admission) if task is not None]
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            await service.stop()
            await admin.stop()
            store.close()

    asyncio.run(scenario())


def test_graph_backend_is_installed_before_readiness_warmup(runtime, monkeypatch):
    installed = []
    backend = types.SimpleNamespace(failed=False)
    monkeypatch.setitem(sys.modules, "flashinfer_backend", types.SimpleNamespace(
        install=lambda model: installed.append(model) or backend,
        share_fused_weights=lambda *args, **kwargs: 0))
    engine = accelerated_engine(runtime, monkeypatch, lambda *args, **kwargs: None)
    engine.flashinfer_graphs = True
    engine.load()
    assert installed == [engine._model]
    assert engine._flashinfer_backend is backend
    assert engine.capabilities["inference_acceleration"] == "flashinfer+cuda-graphs"
    assert all(call.get("generation_config").num_step == 32 for call in engine._model.calls if call.get("generation_config"))


@pytest.mark.parametrize("segmented", [False, True])
def test_failed_graph_backend_requires_worker_replacement_in_every_generation_path(runtime, monkeypatch, segmented):
    engine = runtime.engine
    engine._flashinfer_backend = types.SimpleNamespace(failed=True)
    if segmented:
        calls = 0

        def preflight(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _SegmentBudgetError("Needs segmentation")

        monkeypatch.setattr(engine, "_preflight", preflight)
    with pytest.raises(WorkerRestartRequired) as error:
        engine.execute("speech", {"text": "fail", "voice": "female_1"})
    assert error.value.recoverable is True


@pytest.mark.parametrize("name", ["_trt_backend", "_flashinfer_backend"])
def test_process_boundary_keeps_recovery_when_rng_cleanup_replaces_backend_error(monkeypatch, name):
    import inference_pool

    def fail(*args):
        raise RuntimeError("CUDA RNG restoration failed")

    monkeypatch.setattr(inference_pool, "_MODEL", types.SimpleNamespace(**{name: types.SimpleNamespace(failed=True)}, execute_pinned_speech=fail))
    with pytest.raises(WorkerRestartRequired) as error:
        inference_pool._synthesize_job({"id": "a"*32, "payload": {}})
    assert error.value.recoverable is True


def test_graph_setting_requires_a_boolean(runtime):
    with pytest.raises(ValueError, match="flashinfer_graphs"):
        OmniVoiceEngine(**runtime.settings, flashinfer_graphs="1")
