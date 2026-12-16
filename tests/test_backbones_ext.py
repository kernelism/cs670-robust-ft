"""Backbone registry for the satellite round + the non-timm wrappers (tiny synthetic stand-ins, no downloads)."""
import pytest
import timm
import torch
import torch.nn as nn

from rft.models import BACKBONES, backbone_spec, build_classifier, create_backbone, model_norm_stats

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
NEW_KEYS = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m",
            "clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14")


# ----------------------------------------------------------------------------- backbone_spec
@pytest.mark.parametrize(
    "key,size,mean,std,family,text",
    [
        ("dinov3_vitl16_web", 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "timm", False),
        ("dinov3_vitl16_sat", 224, (0.430, 0.411, 0.296), (0.213, 0.156, 0.143), "timm", False),
        ("satlas_swinv2b", 256, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "satlas", False),
        # HLS band mean/std (x10000 reflectance) / 3000, in R, G, B order (see backbones_ext.PRITHVI_RGB_GAIN)
        ("prithvi_eo2_300m", 224, (1433 / 3000, 1342 / 3000, 1087 / 3000),
         (2178 / 3000, 2179 / 3000, 2248 / 3000), "prithvi", False),
        ("clip_vitl14", 224, CLIP_MEAN, CLIP_STD, "timm", True),
        ("skyclip_vitl14", 224, CLIP_MEAN, CLIP_STD, "open_clip", True),
        ("remoteclip_vitl14", 224, CLIP_MEAN, CLIP_STD, "open_clip", True),
    ],
)
def test_backbone_spec_new_keys(key, size, mean, std, family, text):
    s = backbone_spec(key)
    assert s["input_size"] == size
    assert s["mean"] == pytest.approx(mean, abs=1e-6)
    assert s["std"] == pytest.approx(std, abs=1e-6)
    assert s["family"] == family
    assert s["has_text_tower"] is text
    assert model_norm_stats(key) == (s["mean"], s["std"])


def test_registry_timm_names_for_new_timm_backbones():
    assert BACKBONES["dinov3_vitl16_web"]["timm_name"] == "vit_large_patch16_dinov3.lvd1689m"
    assert BACKBONES["dinov3_vitl16_sat"]["timm_name"] == "vit_large_patch16_dinov3.sat493m"
    # OpenAI CLIP weights need QuickGELU; timm's plain vit_large_patch14_clip_224 builds nn.GELU (cos ~0.89 vs
    # open_clip's encode_image), the _quickgelu_ variant reproduces it exactly
    assert BACKBONES["clip_vitl14"]["timm_name"] == "vit_large_patch14_clip_quickgelu_224.openai"


@pytest.mark.parametrize("key", ["dinov2_vitb14", "clip_vitb16", "test_vit"])
def test_old_backbone_spec_equals_previous_norm_stats(key):
    # the pre-satellite model_norm_stats: build the timm model, resolve its data config
    m = timm.create_model(BACKBONES[key]["timm_name"], pretrained=False, **BACKBONES[key]["kwargs"])
    cfg = timm.data.resolve_data_config({}, model=m)
    s = backbone_spec(key)
    assert s["input_size"] == 224
    assert s["family"] == "timm"
    assert s["mean"] == tuple(cfg["mean"]) and s["std"] == tuple(cfg["std"])
    assert model_norm_stats(key) == (tuple(cfg["mean"]), tuple(cfg["std"]))


def test_backbone_spec_returns_a_copy():
    s = backbone_spec("satlas_swinv2b")
    s["input_size"] = 1
    assert backbone_spec("satlas_swinv2b")["input_size"] == 256


# ----------------------------------------------------------------------------- real architectures (no weights)
def test_dinov3_feature_is_mean_of_patch_tokens_after_final_norm_at_224():
    """Readout decided 2026-12-15 on id_val (LP diagnostic): mean of the 196 patch tokens after the final norm,
    CLS and the 4 register tokens excluded, for both DINOv3 models alike."""
    for key in ("dinov3_vitl16_web", "dinov3_vitl16_sat"):
        kw = BACKBONES[key]["kwargs"]
        assert kw["global_pool"] == "avg" and kw["use_fc_norm"] is False and kw["img_size"] == 224
    bb = create_backbone("dinov3_vitl16_sat", pretrained=False).eval()
    assert bb.global_pool == "avg" and bb.num_prefix_tokens == 5 and isinstance(bb.norm, nn.LayerNorm)
    assert isinstance(bb.fc_norm, nn.Identity) and isinstance(bb.head, nn.Identity)
    assert bb.patch_embed.grid_size == (14, 14)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        f = bb(x)
        tokens = bb.forward_features(x)        # final norm already applied (use_fc_norm=False)
        assert tokens.shape == (1, 5 + 196, 1024) and f.shape == (1, 1024)
        assert torch.allclose(f, tokens[:, 5:].mean(1), atol=1e-5)
        assert not torch.allclose(f, tokens[:, 0], atol=1e-3) and not torch.allclose(f, tokens.mean(1), atol=1e-4)


def test_clip_vitl14_feature_is_768d_projection_with_quickgelu():
    from timm.layers import QuickGELU

    m = build_classifier("clip_vitl14", num_classes=62, pretrained=False)
    assert m.feat_dim == 768
    assert all(isinstance(b.mlp.act, QuickGELU) for b in m.backbone.blocks)
    assert m.backbone.patch_embed.grid_size == (16, 16)


def test_satlas_real_architecture_is_swin_v2_b_without_stochastic_depth():
    from torchvision.ops import StochasticDepth

    bb = create_backbone("satlas_swinv2b", pretrained=False)
    assert bb.num_features == 1024
    assert all(m.p == 0.0 for m in bb.modules() if isinstance(m, StochasticDepth))


# ----------------------------------------------------------------------------- tiny wrappers: every family
@pytest.mark.parametrize("key", ["test_open_clip", "test_satlas", "test_prithvi"])
def test_tiny_wrapper_forward_backward_and_classifier(key):
    size = backbone_spec(key)["input_size"]
    m = build_classifier(key, num_classes=5, pretrained=False, feat_norm=True).train()
    x = torch.randn(2, 3, size, size)
    f = m.features(x)
    assert f.shape == (2, m.feat_dim)
    assert m.feat_dim == m.backbone.num_features
    out = m(x)
    assert out.shape == (2, 5)
    out.sum().backward()
    grads = [p.grad for p in m.backbone.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("key", ["test_open_clip", "test_satlas", "test_prithvi"])
def test_tiny_wrapper_grad_checkpointing_same_gradients(key):
    size = backbone_spec(key)["input_size"]
    x = torch.randn(2, 3, size, size)
    grads = []
    for ckpt in (False, True):
        m = build_classifier(key, num_classes=3, pretrained=False, grad_checkpointing=ckpt).train()
        torch.manual_seed(0)
        nn.init.normal_(m.head.weight)
        m(x).sum().backward()
        grads.append([p.grad.clone() for p in m.backbone.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) > 0
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("key", ["test_open_clip", "test_satlas", "test_prithvi"])
def test_tiny_pretrained_init_is_fixed(key):
    torch.manual_seed(1)
    a = create_backbone(key)
    torch.manual_seed(2)
    b = create_backbone(key)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


def test_backbone_has_no_text_tower_params():
    bb = create_backbone("test_open_clip", pretrained=False)
    assert all(k.startswith("visual.") for k in bb.state_dict())


# ----------------------------------------------------------------------------- open_clip
def test_open_clip_wrapper_equals_encode_image():
    from rft.backbones_ext import create_open_clip_model

    clip, _ = create_open_clip_model(BACKBONES["test_open_clip"], pretrained=True)
    bb = create_backbone("test_open_clip").eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(bb(x), clip.eval().encode_image(x), atol=1e-6)


def test_clean_open_clip_state_dict_strips_ddp_prefix_and_loads_exactly(tmp_path):
    from rft.backbones_ext import clean_open_clip_state_dict, create_open_clip_model, load_exact

    clip, _ = create_open_clip_model(BACKBONES["test_open_clip"], pretrained=True)
    ckpt = {"epoch": 3, "name": "x", "state_dict": {"module." + k: v for k, v in clip.state_dict().items()},
            "optimizer": {"state": {}}}
    sd = clean_open_clip_state_dict(ckpt)
    assert set(sd) == set(clip.state_dict())
    fresh, _ = create_open_clip_model(dict(BACKBONES["test_open_clip"], fixed_init_seed=99), pretrained=True)
    report = load_exact(fresh, sd, what="tiny clip")
    assert report["missing"] == [] and report["unexpected"] == []
    with pytest.raises(RuntimeError):
        load_exact(fresh, {k: v for k, v in list(sd.items())[1:]}, what="tiny clip")


def test_open_clip_registry_names_activation_and_weights():
    from rft.backbones_ext import OPEN_CLIP_WEIGHTS

    # both continued from OpenAI CLIP-L/14 with open_clip's openai loader, which builds QuickGELU
    for key, weights in (("skyclip_vitl14", "skyclip"), ("remoteclip_vitl14", "remoteclip")):
        assert BACKBONES[key]["open_clip_name"] == "ViT-L-14-quickgelu"
        assert BACKBONES[key]["weights"] == weights and weights in OPEN_CLIP_WEIGHTS


def test_remoteclip_vitl14_architecture_is_768d_projection_with_quickgelu():
    from open_clip.transformer import QuickGELU

    bb = create_backbone("remoteclip_vitl14", pretrained=False)
    assert bb.num_features == 768
    assert all(isinstance(b.mlp.gelu, QuickGELU) for b in bb.visual.transformer.resblocks)
    assert len(bb.visual.transformer.resblocks) == 24 and bb.visual.image_size == (224, 224)


def _tiny_clip(seed):
    import open_clip

    from rft.backbones_ext import TINY_CLIP_CFG, _fixed_init

    return _fixed_init(seed, lambda: open_clip.CLIP(**TINY_CLIP_CFG))


def test_remoteclip_weights_load_exactly_through_the_registry(tmp_path, monkeypatch):
    """No download: open_clip.create_model returns a tiny CLIP, the 'checkpoint' is a plain state dict file like
    RemoteCLIP-ViT-L-14.pt; the backbone must carry exactly those weights and report its source."""
    import open_clip

    import rft.backbones_ext as ext

    src = _tiny_clip(7)
    ckpt = tmp_path / "RemoteCLIP-ViT-L-14.pt"
    torch.save(src.state_dict(), ckpt)
    names = []
    monkeypatch.setattr(open_clip, "create_model", lambda name, pretrained=None: names.append(name) or _tiny_clip(8))
    monkeypatch.setattr(ext, "remoteclip_state_dict_path", lambda: ckpt)
    bb = create_backbone("remoteclip_vitl14").eval()
    assert names == ["ViT-L-14-quickgelu"]
    assert bb.load_report["missing"] == [] and bb.load_report["unexpected"] == []
    assert bb.load_report["source"] == f"{ext.REMOTECLIP_REPO}@{ext.REMOTECLIP_REVISION}/{ext.REMOTECLIP_FILE}"
    for k, v in bb.visual.state_dict().items():
        assert torch.equal(v, src.visual.state_dict()[k])
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(bb(x), src.eval().encode_image(x), atol=1e-6)
    # a checkpoint missing a key must fail loudly
    torch.save({k: v for k, v in src.state_dict().items() if k != "logit_scale"}, ckpt)
    with pytest.raises(RuntimeError):
        create_backbone("remoteclip_vitl14")


# ----------------------------------------------------------------------------- satlas
def test_satlas_wrapper_is_global_avg_pool_after_final_norm():
    from rft.backbones_ext import SwinPooled, tiny_swin_v2

    swin = tiny_swin_v2().eval()
    ref_head = swin.head
    swin.head = nn.Identity()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        ref = swin(x)  # torchvision: features -> norm -> permute -> avgpool -> flatten -> head(Identity)
        bb = SwinPooled(swin).eval()
        assert torch.allclose(bb(x), ref, atol=1e-6)
    assert bb.num_features == ref_head.in_features


# ----------------------------------------------------------------------------- prithvi
def test_prithvi_band_mapping_follows_the_config_band_list():
    from rft.backbones_ext import PRITHVI_BAND_ROLE

    bb = create_backbone("test_prithvi", pretrained=False)
    bands = list(bb.bands)
    x = torch.randn(2, 3, 32, 32)  # normalised R, G, B (ToTensor channel order)
    z = bb.to_bands(x)
    assert z.shape == (2, len(bands), 1, 32, 32)  # (B, C, T=1, H, W)
    role = {b: PRITHVI_BAND_ROLE.get(b) for b in bands}
    for c, name in enumerate(bands):
        if role[name] == "red":
            assert torch.equal(z[:, c, 0], x[:, 0])
        elif role[name] == "green":
            assert torch.equal(z[:, c, 0], x[:, 1])
        elif role[name] == "blue":
            assert torch.equal(z[:, c, 0], x[:, 2])
        else:  # NIR / SWIR: the band mean, i.e. 0 after normalisation
            assert torch.count_nonzero(z[:, c]) == 0
    assert sorted(r for r in role.values() if r) == ["blue", "green", "red"]


def test_prithvi_band_mapping_with_a_permuted_band_list():
    from rft.backbones_ext import PrithviRGB, build_prithvi_encoder, TINY_PRITHVI_CFG

    cfg = dict(TINY_PRITHVI_CFG, bands=["B07", "B04", "B05", "B02", "B06", "B03"])
    bb = PrithviRGB(build_prithvi_encoder(cfg), cfg["bands"])
    x = torch.randn(1, 3, 32, 32)
    z = bb.to_bands(x)
    assert torch.equal(z[:, 1, 0], x[:, 0]) and torch.equal(z[:, 5, 0], x[:, 1]) and torch.equal(z[:, 3, 0], x[:, 2])


def test_prithvi_feature_is_mean_of_normed_tokens_without_cls():
    bb = create_backbone("test_prithvi", pretrained=False).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        tokens = bb.encoder.forward_features(bb.to_bands(x))[-1]  # last block, after final norm
        assert torch.allclose(bb(x), tokens[:, 1:].mean(1), atol=1e-5)


def test_prithvi_rgb_norm_stats_from_config():
    from rft.backbones_ext import PRITHVI_RGB_GAIN, TINY_PRITHVI_CFG, prithvi_rgb_norm_stats

    cfg = dict(TINY_PRITHVI_CFG, bands=["B02", "B03", "B04", "B05", "B06", "B07"],
               mean=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], std=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    mean, std = prithvi_rgb_norm_stats(cfg)
    g = PRITHVI_RGB_GAIN
    assert mean == pytest.approx((30 / g, 20 / g, 10 / g)) and std == pytest.approx((3 / g, 2 / g, 1 / g))


def test_prithvi_checkpoint_mapping_from_a_4_frame_mae():
    """The released checkpoint is a 4-frame MAE (encoder + decoder). The T=1 encoder takes the encoder keys,
    drops the decoder, and recomputes the fixed sin-cos pos_embed (= frame-0 slice of the checkpoint's)."""
    from rft.backbones_ext import TINY_PRITHVI_CFG, build_prithvi_encoder, prithvi_encoder_state_dict
    from rft.prithvi_mae import PrithviMAE

    cfg = TINY_PRITHVI_CFG
    torch.manual_seed(0)
    mae = PrithviMAE(img_size=cfg["img_size"], patch_size=cfg["patch_size"], num_frames=4, in_chans=cfg["in_chans"],
                     embed_dim=cfg["embed_dim"], depth=cfg["depth"], num_heads=cfg["num_heads"],
                     decoder_embed_dim=cfg["decoder_embed_dim"], decoder_depth=cfg["decoder_depth"],
                     decoder_num_heads=cfg["decoder_num_heads"], mlp_ratio=cfg["mlp_ratio"])
    enc = build_prithvi_encoder(cfg)
    sd, report = prithvi_encoder_state_dict(mae.state_dict(), enc)
    res = enc.load_state_dict(sd, strict=False)
    assert res.unexpected_keys == [] and res.missing_keys == ["pos_embed"]
    assert report["dropped_non_encoder"] > 0 and report["pos_embed_check"] == "recomputed T=1 == checkpoint frame 0"
    assert torch.equal(enc.blocks[0].attn.qkv.weight, mae.encoder.blocks[0].attn.qkv.weight)
    bad = dict(mae.state_dict())
    bad["encoder.pos_embed"] = bad["encoder.pos_embed"] + 1
    with pytest.raises(ValueError):
        prithvi_encoder_state_dict(bad, enc)


# ----------------------------------------------------------------------------- download helper
def test_cache_dir_env_override(tmp_path, monkeypatch):
    from rft.backbones_ext import cache_dir

    monkeypatch.setenv("RFT_CACHE_DIR", str(tmp_path / "c"))
    assert cache_dir() == tmp_path / "c"
    monkeypatch.delenv("RFT_CACHE_DIR")
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "th"))
    assert cache_dir() == tmp_path / "th" / "rft"


def test_new_keys_all_registered():
    for k in NEW_KEYS:
        assert k in BACKBONES


def test_every_pretrained_timm_entry_loads_strictly():
    """timm drops the classifier and loads non-strictly when num_classes != the checkpoint's; never let that happen."""
    for key, spec in BACKBONES.items():
        if spec.get("family", "timm") != "timm" or "fixed_init_seed" in spec:
            continue
        cfg = timm.models.get_pretrained_cfg(spec["timm_name"])
        assert spec["kwargs"].get("num_classes", cfg.num_classes) == cfg.num_classes, key


@pytest.fixture()
def range_server():
    """Local HTTP server for a fixed payload; honours Range unless .ignore_range is set."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    payload = bytes(range(256)) * 1000
    state = dict(ignore_range=False, ranges=[], no_length=False)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            state["ranges"].append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng and not state["ignore_range"] else 0
            body = payload[start:]
            self.send_response(206 if start else 200)
            if not state["no_length"]:   # HTTP/1.0: the body then ends when the connection closes
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/f.bin", payload, state
    srv.shutdown()


def test_download_fresh_resume_and_ignored_range(tmp_path, range_server):
    from rft.backbones_ext import download

    url, payload, state = range_server
    p = download(url, tmp_path / "a" / "f.bin", expected_size=len(payload))
    assert p.read_bytes() == payload and state["ranges"] == [None]
    # resume from a partial .part with a Range request
    part = tmp_path / "b" / "f.bin.part"
    part.parent.mkdir()
    part.write_bytes(payload[:1000])
    p = download(url, tmp_path / "b" / "f.bin", expected_size=len(payload))
    assert p.read_bytes() == payload and state["ranges"][-1] == "bytes=1000-" and not part.exists()
    # server ignores Range (200): start over, still correct
    state["ignore_range"] = True
    part = tmp_path / "c" / "f.bin.part"
    part.parent.mkdir()
    part.write_bytes(b"garbage")
    assert download(url, tmp_path / "c" / "f.bin", expected_size=len(payload)).read_bytes() == payload
    # a complete .part is just renamed (no request)
    n = len(state["ranges"])
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.bin.part").write_bytes(payload)
    assert download(url, tmp_path / "d" / "f.bin", expected_size=len(payload)).read_bytes() == payload
    assert len(state["ranges"]) == n


def test_download_without_content_length_or_expected_size(tmp_path, range_server):
    """A server that omits Content-Length (chunked/streamed) must not raise a false 'incomplete download'."""
    from rft.backbones_ext import download

    url, payload, state = range_server
    state["no_length"] = True
    assert download(url, tmp_path / "a" / "f.bin").read_bytes() == payload
    part = tmp_path / "b" / "f.bin.part"   # resumed, still no Content-Length
    part.parent.mkdir()
    part.write_bytes(payload[:1000])
    assert download(url, tmp_path / "b" / "f.bin").read_bytes() == payload
    assert state["ranges"][-1] == "bytes=1000-"


def test_skyclip_slim_extraction_deletes_zip_and_extracted_checkpoint(tmp_path, monkeypatch):
    import zipfile as zf

    from rft import backbones_ext as ext

    monkeypatch.setenv("RFT_CACHE_DIR", str(tmp_path / "cache"))
    d = tmp_path / "cache" / "skyclip_vitl14"
    d.mkdir(parents=True)
    ck = tmp_path / "epoch_20.pt"
    torch.save(dict(epoch=20, name="x", state_dict={"module.a": torch.ones(2, 3), "module.b": torch.zeros(4)},
                    optimizer={"big": torch.zeros(10)}), ck)
    z = d / "SkyCLIP_ViT_L14_top30pct_filtered_by_CLIP_laion_RS.zip"
    with zf.ZipFile(z, "w") as f:
        f.write(ck, "ckpt/epoch_20.pt")
    monkeypatch.setattr(ext, "download", lambda url, dest, expected_size=None: z)
    slim = ext.skyclip_state_dict_path()
    obj = torch.load(slim, weights_only=False)
    assert set(obj["state_dict"]) == {"a", "b"} and obj["zip_sha256"] and obj["info"]["epoch"] == 20
    assert sorted(p.name for p in d.iterdir()) == [slim.name]   # zip + extracted.pt gone
    assert ext.skyclip_state_dict_path() == slim                # cached: no download


def test_skyclip_slim_extraction_is_locked_against_a_second_process(tmp_path, monkeypatch):
    import threading
    import time
    import zipfile as zf

    from rft import backbones_ext as ext

    monkeypatch.setenv("RFT_CACHE_DIR", str(tmp_path / "cache"))
    d = tmp_path / "cache" / "skyclip_vitl14"
    d.mkdir(parents=True)
    ck = tmp_path / "epoch_20.pt"
    torch.save(dict(epoch=20, state_dict={"module.a": torch.ones(2, 3)}), ck)
    z = d / "SkyCLIP_ViT_L14_top30pct_filtered_by_CLIP_laion_RS.zip"
    with zf.ZipFile(z, "w") as f:
        f.write(ck, "ckpt/epoch_20.pt")
    calls, out, errors = [], [], []

    def slow_download(url, dest, expected_size=None):
        calls.append(url)
        time.sleep(0.3)
        return z
    monkeypatch.setattr(ext, "download", slow_download)

    def worker():
        try:
            out.append(ext.skyclip_state_dict_path())
        except Exception as e:   # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=worker) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors and len(calls) == 1 and len(set(out)) == 1 and out[0].exists()
