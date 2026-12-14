"""Controller tests use fakes; optional weight-sharing tests use CPU Torch."""

from types import SimpleNamespace

import pytest

from flashinfer_backend import FlashInferGraphError, install, move_fused_weights, share_fused_weights

MIB = 1024 * 1024

class FakeCUDA:
    def __init__(self):
        self.allocated = 1000
        self.free = 10**10
        self.events = []

    def memory_allocated(self, device):
        return self.allocated

    def mem_get_info(self, device):
        return self.free, 2 * self.free

    def synchronize(self, device):
        self.events.append("synchronize")


class FakeGraph:
    def __init__(self, cuda, size):
        self.cuda, self.size = cuda, size
        self.fail = False

    def reset(self):
        self.cuda.events.append("reset")
        self.cuda.allocated -= self.size

    def replay(self):
        if self.fail:
            raise RuntimeError("GPU replay failed")


class FakeModel:
    def __init__(self, cuda, context):
        self.device = "cuda:0"
        self.cuda, self.context = cuda, context
        self._fi_enable_cuda_graph = False
        self._fi_graph_buckets = None
        self._fi_graph_cache = {}
        self.capture_size = 100 * MIB
        self.preparations = 0
        self.forward_calls = 0
        self.retired = []
        self.fail_capture = False

    def _prepare_inference_inputs(self, length):
        self.preparations += 1
        return {"input_ids": SimpleNamespace(size=lambda dim: length)}

    def _generate_iterative(self, task, config):
        self.forward_calls += 1
        for length in task.conditional_lens:
            self._prepare_inference_inputs(length)
        if self._fi_enable_cuda_graph:
            key = (task.conditional_lens[0], task.target_lens[0])
            entry = self._fi_graph_cache.get(key)
            if entry is None:
                if self.fail_capture:
                    raise RuntimeError("GPU capture failed")
                self.cuda.allocated += self.capture_size
                entry = {"graph": FakeGraph(self.cuda, self.capture_size),
                         "runner": SimpleNamespace(wrapper=object()), "pos_ids_i32": object(),
                         "logits": object(), "input_ids": object()}
                self.context.update(wrapper=entry["runner"].wrapper, pos_ids=entry["pos_ids_i32"])
                self._fi_graph_cache[key] = entry
                self.retired.append(entry)
            entry["graph"].replay()
        return (tuple(task.conditional_lens), tuple(task.target_lens))


def setup_backend(**options):
    cuda = FakeCUDA()
    context = {"wrapper": None, "pos_ids": None, "doc_slots": None}
    model = FakeModel(cuda, context)
    native = SimpleNamespace(_CTX=context, _generate_iterative_packed=FakeModel._generate_iterative)
    backend = install(model, torch_module=SimpleNamespace(cuda=cuda), native_module=native,
                      **{"max_entries": 2, "max_bytes": 1000 * MIB, "min_free_bytes": 100, **options})
    return model, backend, cuda, native


def run(model, conditional=20, target=10):
    task = SimpleNamespace(batch_size=1, conditional_lens=[conditional], target_lens=[target])
    return model._generate_iterative(task, None)


def test_exact_shape_reuse_prepares_once_and_restores_descriptor():
    model, backend, _, _ = setup_backend()
    assert run(model) == ((20,), (10,))
    assert run(model) == ((20,), (10,))
    assert model.preparations == 2
    assert "_prepare_inference_inputs" not in model.__dict__
    assert model._fi_enable_cuda_graph is False
    status = backend.describe()
    assert (status["captures"], status["hits"], status["graph_segments"]) == (1, 1, 2)
    assert status["cache_bytes_estimate"] == 100 * MIB


def test_lru_eviction_precedes_new_capture_and_releases_all_entry_references():
    model, backend, cuda, native = setup_backend()
    run(model, 20)
    run(model, 30)
    run(model, 20)
    victim = model.retired[1]
    # The global native context still retains the most recently captured entry.
    assert native._CTX["wrapper"] is victim["runner"].wrapper
    run(model, 40)
    assert victim == {}
    assert list(backend.cache) == [(20, 10), (40, 10)]
    assert cuda.events == ["synchronize", "reset"]
    assert backend.describe()["evictions"] == 1
    assert backend.describe()["cache_bytes_estimate"] == 200 * MIB


def test_estimated_byte_budget_evicts_after_oversized_capture_finishes():
    model, backend, cuda, native = setup_backend(max_bytes=150 * MIB)
    model.capture_size = 200 * MIB
    assert run(model) == ((20,), (10,))
    assert not backend.cache
    assert model.retired[0] == {}
    assert native._CTX["wrapper"] is None
    assert native._CTX["pos_ids"] is None
    assert cuda.events == ["synchronize", "reset"]
    # An observed capture larger than the budget disables future admissions.
    run(model)
    assert backend.describe()["memory_fallbacks"] == 1


def test_estimated_byte_budget_evicts_before_count_limit_is_reached():
    model, backend, cuda, _ = setup_backend(max_entries=8, max_bytes=250 * MIB)
    run(model, 20)
    run(model, 30)
    run(model, 40)
    assert list(backend.cache) == [(30, 10), (40, 10)]
    assert backend.describe()["cache_bytes_estimate"] == 200 * MIB
    assert backend.describe()["evictions"] == 1
    assert cuda.allocated == 1000 + 200 * MIB


@pytest.mark.parametrize("conditional,target", [(2040, 10), (10, 20), (20, 0)])
def test_unsupported_shape_remains_eager_without_capture(conditional, target):
    model, backend, _, _ = setup_backend()
    run(model, conditional, target)
    assert backend.describe()["shape_fallbacks"] == 1
    assert backend.describe()["eager_segments"] == 1
    assert not backend.cache


def test_low_free_memory_falls_back_before_capture_but_cached_graph_can_replay():
    model, backend, cuda, _ = setup_backend()
    run(model)
    cuda.free = 0
    run(model)
    run(model, 30)
    assert backend.describe()["hits"] == 1
    assert backend.describe()["captures"] == 1
    assert backend.describe()["memory_fallbacks"] == 1


def test_batch_fallback_preserves_original_preparation():
    model, backend, _, _ = setup_backend()
    task = SimpleNamespace(batch_size=2, conditional_lens=[20, 30], target_lens=[10, 10])
    assert model._generate_iterative(task, None) == ((20, 30), (10, 10))
    assert backend.describe()["batch_fallbacks"] == 1
    assert model.preparations == 2
    assert not backend.cache


@pytest.mark.parametrize("failure", ["capture", "replay"])
def test_gpu_error_poisoning_restores_guards_and_never_retries_eagerly(failure):
    model, backend, _, _ = setup_backend()
    original = model._prepare_inference_inputs
    model._prepare_inference_inputs = original
    if failure == "capture":
        model.fail_capture = True
    else:
        run(model)
        next(iter(backend.cache.values()))["graph"].fail = True
    before = model.forward_calls
    with pytest.raises(FlashInferGraphError, match="replace this worker"):
        run(model)
    assert model._prepare_inference_inputs is original
    assert model._fi_enable_cuda_graph is False
    assert backend.failed
    with pytest.raises(FlashInferGraphError, match="requires replacement"):
        run(model)
    assert model.forward_calls == before + 1


@pytest.mark.parametrize("options", [{"max_entries": 0}, {"max_bytes": True},
                                     {"max_packed_length": -1}, {"min_free_bytes": -1}])
def test_invalid_limits_fail_before_modifying_model(options):
    with pytest.raises(ValueError):
        setup_backend(**options)


def test_install_rejects_buckets_and_reinstallation():
    model, _, cuda, native = setup_backend()
    with pytest.raises(RuntimeError, match="immediately after"):
        install(model, torch_module=SimpleNamespace(cuda=cuda), native_module=native)
    fresh = FakeModel(cuda, native._CTX)
    fresh._fi_graph_buckets = [5]
    with pytest.raises(RuntimeError, match="immediately after"):
        install(fresh, torch_module=SimpleNamespace(cuda=cuda), native_module=native)


def test_eviction_synchronization_failure_poisoning_restores_methods():
    model, backend, cuda, _ = setup_backend(max_entries=1)
    run(model)

    def failed_synchronize(device):
        raise RuntimeError("asynchronous CUDA error")

    cuda.synchronize = failed_synchronize
    with pytest.raises(FlashInferGraphError):
        run(model, 30)
    assert backend.failed
    assert "_prepare_inference_inputs" not in model.__dict__
    assert model._fi_enable_cuda_graph is False
    assert backend.describe()["captures"] == 1


def test_default_cache_keeps_two_recent_shapes_and_releases_older_graphs():
    cuda = FakeCUDA()
    context = {"wrapper": None, "pos_ids": None, "doc_slots": None}
    model = FakeModel(cuda, context)
    native = SimpleNamespace(_CTX=context, _generate_iterative_packed=FakeModel._generate_iterative)
    backend = install(model, torch_module=SimpleNamespace(cuda=cuda), native_module=native)
    run(model, 20)
    run(model, 30)
    run(model, 20)  # Keep this hot shape while a third shape arrives.
    run(model, 40)
    assert list(backend.cache) == [(20, 10), (40, 10)]
    assert backend.describe()["evictions"] == 1
    assert backend.describe()["hits"] == 1
    assert cuda.events.count("reset") == 1


@pytest.fixture
def fused_model():
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model._fi_enable_cuda_graph = False
    model._fi_graph_cache = {}
    model._fi_graph_buckets = None
    model.llm = torch.nn.Module()
    model.llm.layers = torch.nn.ModuleList()
    for _ in range(2):
        layer = torch.nn.Module()
        layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
        for name, rows in (("q_proj", 4), ("k_proj", 2), ("v_proj", 2)):
            setattr(layer.self_attn, name, torch.nn.Linear(3, rows, bias=False, dtype=torch.float16))
        for name in ("gate_proj", "up_proj"):
            setattr(layer.mlp, name, torch.nn.Linear(3, 5, bias=False, dtype=torch.float16))
        with torch.inference_mode():
            layer.self_attn._fi_w_qkv = torch.cat(
                [getattr(layer.self_attn, name).weight for name in ("q_proj", "k_proj", "v_proj")])
            layer.mlp._fi_w_gate_up = torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight])
        model.llm.layers.append(layer)
    return torch, model.eval()


def test_weight_sharing_preserves_values_parameters_fused_pointers_and_is_idempotent(fused_model):
    torch, model = fused_model
    parameters = list(model.parameters())
    identities = [id(parameter) for parameter in parameters]
    snapshots = [parameter.detach().clone() for parameter in parameters]
    fused = [tensor for layer in model.llm.layers
             for tensor in (layer.self_attn._fi_w_qkv, layer.mlp._fi_w_gate_up)]
    pointers = [tensor.data_ptr() for tensor in fused]
    inputs = torch.tensor([[0.25, -0.5, 0.75]], dtype=torch.float16)
    with torch.inference_mode():
        outputs = [torch.nn.functional.linear(inputs, tensor).clone() for tensor in fused]
    expected = sum(parameter.numel() * parameter.element_size() for parameter in parameters)

    assert share_fused_weights(model, torch_module=torch) == expected
    assert [id(parameter) for parameter in model.parameters()] == identities
    assert [tensor.data_ptr() for tensor in fused] == pointers
    assert all(torch.equal(parameter, snapshot) for parameter, snapshot in zip(parameters, snapshots))
    with torch.inference_mode():
        assert all(torch.equal(torch.nn.functional.linear(inputs, tensor), output)
                   for tensor, output in zip(fused, outputs))
    for layer in model.llm.layers:
        for owner, tensor, names in (
            (layer.self_attn, layer.self_attn._fi_w_qkv, ("q_proj", "k_proj", "v_proj")),
            (layer.mlp, layer.mlp._fi_w_gate_up, ("gate_proj", "up_proj")),
        ):
            offset = 0
            for name in names:
                parameter = getattr(owner, name).weight
                assert parameter.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
                assert parameter.storage_offset() == offset * tensor.shape[1]
                assert parameter.is_contiguous()
                offset += parameter.shape[0]
    assert share_fused_weights(model, torch_module=torch) == 0


@pytest.mark.parametrize("invalid", ["missing", "values", "dtype", "device", "layout", "rows",
                                     "tied_parameter", "tied_storage", "external_tie"])
def test_invalid_last_fusion_fails_before_any_parameter_is_rebound(fused_model, invalid):
    torch, model = fused_model
    owner = model.llm.layers[-1].mlp
    if invalid == "missing":
        del owner._fi_w_gate_up
    elif invalid == "values":
        with torch.inference_mode():
            owner._fi_w_gate_up[-1, -1] += 1
    elif invalid == "dtype":
        owner._fi_w_gate_up = owner._fi_w_gate_up.float()
    elif invalid == "device":
        owner._fi_w_gate_up = owner._fi_w_gate_up.to("meta")
    elif invalid == "layout":
        owner._fi_w_gate_up = owner._fi_w_gate_up.t().contiguous().t()
    elif invalid == "rows":
        owner._fi_w_gate_up = torch.cat([owner._fi_w_gate_up, owner._fi_w_gate_up[:1]])
    elif invalid in {"tied_parameter", "tied_storage"}:
        owner.up_proj.weight = (owner.gate_proj.weight if invalid == "tied_parameter"
                                else torch.nn.Parameter(owner.gate_proj.weight.detach()))
        with torch.inference_mode():
            owner._fi_w_gate_up = torch.cat([owner.gate_proj.weight, owner.up_proj.weight])
    else:
        model.another_weight = owner.gate_proj.weight
    parameters = list(model.parameters())
    pointers = [parameter.data_ptr() for parameter in parameters]

    with pytest.raises(RuntimeError):
        share_fused_weights(model, torch_module=torch)
    assert [parameter.data_ptr() for parameter in parameters] == pointers


def test_weight_sharing_rejects_training_model(fused_model):
    torch, model = fused_model
    with pytest.raises(RuntimeError, match="eval-only"):
        share_fused_weights(model.train(), torch_module=torch)


def test_shared_views_need_no_tensor_equality_or_same_device_copy(fused_model, monkeypatch):
    torch, model = fused_model
    share_fused_weights(model, torch_module=torch)
    pointers = [parameter.data_ptr() for parameter in model.parameters()]
    monkeypatch.setattr(torch, "equal", lambda *args: pytest.fail("Exact aliases need no value comparison"))
    assert share_fused_weights(model, torch_module=torch) == 0
    assert move_fused_weights(model, "cpu", torch_module=torch) == 0
    assert [parameter.data_ptr() for parameter in model.parameters()] == pointers


def test_fused_moves_copy_once_then_registered_moves_keep_aliases_and_dtypes(fused_model, monkeypatch):
    torch, model = fused_model
    # Keep mixed dtypes, as in the real FP16 LLM / FP32 codec model.
    mlp = model.llm.layers[-1].mlp
    mlp.to(dtype=torch.float32)
    mlp._fi_w_gate_up = mlp._fi_w_gate_up.float()
    model.other = torch.nn.Linear(3, 2, bias=False, dtype=torch.float32).eval()
    share_fused_weights(model, torch_module=torch)
    parameters = list(model.parameters())
    identities = [id(parameter) for parameter in parameters]
    dtypes = [parameter.dtype for parameter in parameters]
    snapshots = [parameter.detach().clone() for parameter in parameters]
    original_to, original_equal = torch.Tensor.to, torch.equal
    copies, fused_ids = [], set()

    def copy_fused(tensor, destination, *args, **kwargs):
        if id(tensor) in fused_ids:
            # CPU-only tests emulate transport with a real dtype-preserving copy.
            assert torch.device(destination) == torch.device("cpu")
            copies.append(tensor.numel() * tensor.element_size())
            return tensor.clone()
        return original_to(tensor, destination, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy_fused)
    monkeypatch.setattr(torch, "equal", lambda *args: pytest.fail("Moving aliases needs no value comparison"))
    for _ in range(2):
        groups = [(owner, name) for layer in model.llm.layers for owner, name in (
            (layer.self_attn, "_fi_w_qkv"), (layer.mlp, "_fi_w_gate_up"))]
        fused_ids = {id(getattr(owner, name)) for owner, name in groups}
        pointers = [getattr(owner, name).data_ptr() for owner, name in groups]
        expected = sum(getattr(owner, name).numel() * getattr(owner, name).element_size()
                       for owner, name in groups)
        copies.clear()
        assert move_fused_weights(model, "cpu", torch_module=torch) == expected
        assert len(copies) == len(groups) and sum(copies) == expected
        assert all(getattr(owner, name).data_ptr() != pointer
                   for (owner, name), pointer in zip(groups, pointers))
        projection_pointers = [parameter.data_ptr() for parameter in parameters]
        with torch.inference_mode():
            model.to("cpu")
        assert [parameter.data_ptr() for parameter in parameters] == projection_pointers
        assert [id(parameter) for parameter in model.parameters()] == identities
        assert [parameter.dtype for parameter in parameters] == dtypes
        assert all(original_equal(parameter, snapshot) for parameter, snapshot in zip(parameters, snapshots))
        for layer in model.llm.layers:
            for owner, name, names in (
                (layer.self_attn, "_fi_w_qkv", ("q_proj", "k_proj", "v_proj")),
                (layer.mlp, "_fi_w_gate_up", ("gate_proj", "up_proj")),
            ):
                fused = getattr(owner, name)
                offset = 0
                for projection in names:
                    parameter = getattr(owner, projection).weight
                    assert parameter.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()
                    assert parameter.storage_offset() == offset * fused.shape[1]
                    offset += parameter.shape[0]


@pytest.mark.parametrize("invalid", ["unshared", "wrong_offset", "graph", "cache", "buckets"])
def test_fused_move_rejects_invalid_last_source_before_any_copy_or_mutation(fused_model, monkeypatch, invalid):
    torch, model = fused_model
    share_fused_weights(model, torch_module=torch)
    mlp = model.llm.layers[-1].mlp
    with torch.inference_mode():
        if invalid == "unshared":
            mlp.up_proj.weight.data = mlp.up_proj.weight.clone()
        elif invalid == "wrong_offset":
            mlp.up_proj.weight.data = mlp._fi_w_gate_up[:5]
        elif invalid == "graph":
            model._fi_enable_cuda_graph = True
        elif invalid == "cache":
            model._fi_graph_cache = {"captured": object()}
        else:
            model._fi_graph_buckets = [1]
    pointers = [parameter.data_ptr() for parameter in model.parameters()]
    monkeypatch.setattr(torch.Tensor, "to", lambda *args, **kwargs: pytest.fail("Validation must precede copies"))
    monkeypatch.setattr(torch, "equal", lambda *args: pytest.fail("Source aliases need structural validation"))
    with pytest.raises(RuntimeError):
        move_fused_weights(model, "cpu", torch_module=torch)
    assert [parameter.data_ptr() for parameter in model.parameters()] == pointers


def test_clone_execution_after_migration_never_builds_an_autograd_graph(tmp_path):
    torch = pytest.importorskip("torch")
    from engine import OmniVoiceEngine

    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)).eval()
    data = torch.ones(1, 3)
    engine = OmniVoiceEngine(model_id="test", model_revision="fixed", cache_dir=tmp_path,
        voices_dir=tmp_path, device="cpu", auto_download_models=False)
    engine._torch, engine._model, engine._ready = torch, model, True
    engine._clone_voice = lambda payload: model(data)
    expected = engine.execute("clone_voice", {})
    for _ in range(2):
        # Device migration creates inference parameters without changing values.
        with torch.inference_mode():
            model._apply(lambda tensor: tensor.clone())
        assert next(model.parameters()).is_inference()
        with pytest.raises(RuntimeError, match="Inference tensors cannot be saved"):
            model(data)
        assert not torch.is_inference_mode_enabled()
        actual = engine.execute("clone_voice", {})
        assert torch.equal(actual, expected) and not actual.requires_grad
