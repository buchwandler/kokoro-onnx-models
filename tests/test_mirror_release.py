from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "mirror_release.py"
spec = importlib.util.spec_from_file_location("mirror_release", MODULE_PATH)
assert spec and spec.loader
mirror_release = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mirror_release
spec.loader.exec_module(mirror_release)


def asset_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_normalize_assets_supports_legacy_and_mapped_entries() -> None:
    assets = mirror_release.normalize_assets(
        [
            "foo.bin",
            {
                "source": "upstream.npz",
                "name": "release.bin",
                "size": 3,
                "sha256": "abc",
            },
        ]
    )

    assert assets == [
        mirror_release.MirrorAsset(source="foo.bin", name="foo.bin"),
        mirror_release.MirrorAsset(
            source="upstream.npz", name="release.bin", size=3, sha256="abc"
        ),
    ]


def test_huggingface_sources_use_pinned_revision_and_source_paths() -> None:
    assets = [mirror_release.MirrorAsset("voices/test.npz", "test.bin")]
    urls, source = mirror_release.huggingface_sources(
        {
            "source_repository": "source/repo",
            "source_revision": "a1b2c3",
        },
        assets,
    )

    assert urls["test.bin"] == (
        "https://huggingface.co/source/repo/resolve/"
        "a1b2c3/voices/test.npz?download=true"
    )
    assert source == {
        "type": "huggingface",
        "repository": "source/repo",
        "revision": "a1b2c3",
    }


def test_github_sources_use_pinned_revision_and_source_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets = [mirror_release.MirrorAsset("model.onnx", "model.onnx")]
    requests: list[str] = []
    release = {
        "html_url": "https://github.com/source/repo/releases/tag/model-files-v1.0",
        "assets": [
            {
                "name": "model.onnx",
                "browser_download_url": "https://example.test/model.onnx",
            }
        ],
    }
    monkeypatch.setattr(
        mirror_release,
        "request_json",
        lambda url: requests.append(url) or release,
    )

    urls, source = mirror_release.github_sources(
        {
            "source_repository": "source/repo",
            "source_revision": "model-files-v1.0",
        },
        assets,
    )

    assert requests == [
        "https://api.github.com/repos/source/repo/releases/tags/model-files-v1.0"
    ]
    assert urls == {"model.onnx": "https://example.test/model.onnx"}
    assert source == {
        "type": "github-release",
        "repository": "source/repo",
        "revision": "model-files-v1.0",
        "tag": "model-files-v1.0",
        "url": "https://github.com/source/repo/releases/tag/model-files-v1.0",
    }


def test_main_preserves_bytes_when_mapping_source_to_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = b"model bytes"
    voices = b"npz bytes"
    catalog = {
        "target_repository": "buchwandler/kokoro-onnx-models",
        "releases": {
            "martin": {
                "kind": "mirror",
                "source_type": "huggingface",
                "source_repository": "Godelaune/model",
                "source_revision": "revision",
                "tag": "model-files-martin",
                "model_version": "1.0",
                "release_version": 1,
                "license": "Apache-2.0",
                "assets": [
                    {
                        "source": "model.onnx",
                        "name": "release.onnx",
                        "size": len(model),
                        "sha256": asset_hash(model),
                    },
                    {
                        "source": "voices.npz",
                        "name": "release.bin",
                        "size": len(voices),
                        "sha256": asset_hash(voices),
                    },
                ],
            }
        },
    }
    catalog_path = tmp_path / "releases.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(mirror_release, "CATALOG", catalog_path)
    payloads = {"model.onnx": model, "voices.npz": voices}

    def fake_download(url: str, path: Path) -> None:
        source_name = url.rsplit("/", 1)[-1].split("?", 1)[0]
        path.write_bytes(payloads[source_name])

    monkeypatch.setattr(mirror_release, "download", fake_download)
    monkeypatch.setattr(
        "sys.argv", ["mirror_release.py", "martin", "--dist", str(tmp_path / "dist")]
    )

    assert mirror_release.main() == 0
    output = tmp_path / "dist" / "model-files-martin"
    assert (output / "release.onnx").read_bytes() == model
    assert (output / "release.bin").read_bytes() == voices
    manifest = json.loads(
        (output / "release-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["model_version"] == "1.0"
    assert manifest["release_version"] == 1
    assert manifest["source"] == {
        "type": "huggingface",
        "repository": "Godelaune/model",
        "revision": "revision",
    }


def test_main_derives_vocabulary_transform_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = json.dumps({"model": {"vocab": {"a": 1, "b": 2}}}).encode()
    vocabulary = b'{\n  "a": 1,\n  "b": 2\n}\n'
    catalog = {
        "target_repository": "target/repo",
        "releases": {
            "test": {
                "kind": "mirror",
                "source_type": "huggingface",
                "source_repository": "source/repo",
                "source_revision": "revision",
                "tag": "tag",
                "model_version": "1.0",
                "release_version": 1,
                "license": "Apache-2.0",
                "assets": [
                    {
                        "source": "tokenizer.json",
                        "name": "vocab.json",
                        "transform": "vocabulary",
                        "source_size": len(tokenizer),
                        "source_sha256": asset_hash(tokenizer),
                        "size": len(vocabulary),
                        "sha256": asset_hash(vocabulary),
                    }
                ],
            }
        },
    }
    catalog_path = tmp_path / "releases.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(mirror_release, "CATALOG", catalog_path)

    def fake_download(url: str, path: Path) -> None:
        path.write_bytes(tokenizer)

    monkeypatch.setattr(mirror_release, "download", fake_download)
    monkeypatch.setattr(
        "sys.argv", ["mirror_release.py", "test", "--dist", str(tmp_path / "dist")]
    )

    assert mirror_release.main() == 0
    output = tmp_path / "dist" / "tag" / "vocab.json"
    assert output.read_bytes() == vocabulary


def test_mismatch_is_rejected_before_any_asset_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = b"good"
    bad = b"bad"
    catalog = {
        "target_repository": "target/repo",
        "releases": {
            "test": {
                "kind": "mirror",
                "source_type": "huggingface",
                "source_repository": "source/repo",
                "source_revision": "revision",
                "tag": "tag",
                "model_version": "1.0",
                "release_version": 1,
                "license": "Apache-2.0",
                "assets": [
                    {
                        "source": "good",
                        "name": "good.bin",
                        "size": len(good),
                        "sha256": asset_hash(good),
                    },
                    {
                        "source": "bad",
                        "name": "bad.bin",
                        "size": 99,
                        "sha256": asset_hash(bad),
                    },
                ],
            }
        },
    }
    catalog_path = tmp_path / "releases.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(mirror_release, "CATALOG", catalog_path)

    def fake_download(url: str, path: Path) -> None:
        path.write_bytes(good if url.endswith("/good?download=true") else bad)

    monkeypatch.setattr(mirror_release, "download", fake_download)
    monkeypatch.setattr(
        "sys.argv", ["mirror_release.py", "test", "--dist", str(tmp_path / "dist")]
    )

    with pytest.raises(SystemExit, match="Size mismatch for bad.bin"):
        mirror_release.main()

    output = tmp_path / "dist" / "tag"
    assert not (output / "good.bin").exists()
    assert not (output / "bad.bin").exists()
    assert not list(output.glob("*.part"))


def test_normalize_assets_preserves_component() -> None:
    assets = mirror_release.normalize_assets(
        [
            {
                "source": "onnx/prosody_fp32.onnx",
                "name": "prosody.onnx",
                "role": "model",
                "quality": "fp32",
                "component": "prosody",
            }
        ]
    )
    assert assets == [
        mirror_release.MirrorAsset(
            source="onnx/prosody_fp32.onnx",
            name="prosody.onnx",
            role="model",
            quality="fp32",
            component="prosody",
        )
    ]


def test_pack_voice_archive_is_deterministic_and_named(tmp_path: Path) -> None:
    import numpy as np

    sources = []
    for name, values in (("voice_b", [1.0, 2.0]), ("voice_a", [3.0, 4.0])):
        path = tmp_path / f"{name}.bin"
        np.asarray(values * 4, dtype="<f4").tofile(path)
        sources.append((mirror_release.VoiceSource(name, f"voices/{name}.bin"), path))

    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    provenance_first = mirror_release.pack_voice_archive(sources, first, style_width=4)
    provenance_second = mirror_release.pack_voice_archive(
        sources, second, style_width=4
    )

    assert first.read_bytes() == second.read_bytes()
    assert [item["target_member"] for item in provenance_first] == [
        "voice_b",
        "voice_a",
    ]
    assert provenance_first == provenance_second

    with np.load(first, allow_pickle=False) as archive:
        assert archive.files == ["voice_b", "voice_a"]
        assert archive["voice_a"].shape == (2, 4)
        assert archive["voice_a"].dtype == np.float32


@pytest.mark.parametrize("payload", [b"bad", b"\x00" * 12 + b"\x00\x00"])
def test_pack_voice_archive_rejects_invalid_voice_bytes(
    tmp_path: Path, payload: bytes
) -> None:
    path = tmp_path / "voice.bin"
    path.write_bytes(payload)
    source = mirror_release.VoiceSource("voice", "voices/voice.bin")

    with pytest.raises(SystemExit):
        mirror_release.pack_voice_archive([(source, path)], tmp_path / "voices.npz")


def test_voice_sources_support_per_source_metadata() -> None:
    sources = mirror_release._voice_sources(
        {"source_repository": "primary/repo", "source_revision": "primary-rev"},
        {
            "source_format": "raw-float32-le",
            "source_assets": [
                {
                    "name": "af_test",
                    "path": "voices/af_test.pt",
                    "repository": "example/voices",
                    "revision": "012345",
                    "format": "torch-pt",
                    "size": 123,
                    "sha256": "a" * 64,
                }
            ],
        },
    )
    assert sources == [
        mirror_release.VoiceSource(
            name="af_test",
            path="voices/af_test.pt",
            size=123,
            sha256="a" * 64,
            repository="example/voices",
            revision="012345",
            format="torch-pt",
        )
    ]


def test_voice_array_loads_torch_pack_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    calls = {}

    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.zeros((510, 1, 256), dtype=np.float32)

    def load(path, **kwargs):
        calls.update(kwargs)
        return FakeTensor()

    fake_torch = SimpleNamespace(Tensor=FakeTensor, load=load)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    array = mirror_release._voice_array(
        Path("unused.pt"),
        mirror_release.VoiceSource("voice", "voices/voice.pt", format="torch-pt"),
        256,
    )

    assert array.shape == (510, 256)
    assert array.dtype == np.float32
    assert calls == {"map_location": "cpu", "weights_only": True}


@pytest.mark.parametrize(
    ("source", "values", "match"),
    [
        (
            mirror_release.VoiceSource("voice", "voice.pt", format="torch-pt"),
            "not-a-tensor",
            "plain torch.Tensor",
        ),
        (
            mirror_release.VoiceSource("voice", "voice.pt", format="torch-pt"),
            np.zeros((510, 255), dtype=np.float32),
            r"expected \[rows, 256\]",
        ),
        (
            mirror_release.VoiceSource("voice", "voice.pt", format="unknown"),
            None,
            "Unsupported voice source format",
        ),
    ],
)
def test_voice_array_rejects_invalid_sources(
    monkeypatch: pytest.MonkeyPatch, source, values, match: str
) -> None:

    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return values

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        load=lambda path, **kwargs: values if isinstance(values, str) else FakeTensor(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(SystemExit, match=match):
        mirror_release._voice_array(Path("unused.pt"), source, 256)


def test_pack_voice_archive_rejects_wrong_row_count(tmp_path: Path) -> None:
    import numpy as np

    path = tmp_path / "voice.bin"
    np.zeros((509, 256), dtype="<f4").tofile(path)
    source = mirror_release.VoiceSource("voice", "voices/voice.bin")

    with pytest.raises(SystemExit, match="expected 510"):
        mirror_release.pack_voice_archive(
            [(source, path)], tmp_path / "voices.npz", expected_rows=510
        )


def test_voice_array_rejects_non_finite_torch_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            values = np.zeros((510, 256), dtype=np.float32)
            values[0, 0] = np.nan
            return values

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=FakeTensor,
            load=lambda path, **kwargs: FakeTensor(),
        ),
    )

    with pytest.raises(SystemExit, match="non-finite"):
        mirror_release._voice_array(
            Path("unused.pt"),
            mirror_release.VoiceSource("voice", "voice.pt", format="torch-pt"),
            256,
        )


def test_main_appends_augmentation_assets_and_enrollers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = b"model bytes"
    build_dir = tmp_path / "build" / "inno-tuner-v0.2"
    build_dir.mkdir(parents=True)
    (build_dir / "inno-voicepack-v0.2.onnx").write_bytes(b"graph")
    (build_dir / "inno-tuner-v0.2.npz").write_bytes(b"tuner")
    (build_dir / "inno-tuner-v0.2.json").write_bytes(b"{}")
    enrollers = [
        {
            "id": "inno-v0.2",
            "kind": "kokoro-voicepack-tuner",
            "input": "reference-audio",
            "transcript_required": False,
            "min_seconds": 3.0,
            "recommended_seconds": 5.0,
            "max_seconds": 30.0,
            "output": {
                "format": "kokoro-voicepack-v1",
                "shape": [510, 1, 256],
                "dtype": "float32",
            },
            "model_component": "inno_voicepack",
            "metadata_component": "inno_tuner",
        }
    ]
    catalog = {
        "target_repository": "buchwandler/kokoro-onnx-models",
        "releases": {
            "v1.0": {
                "kind": "mirror",
                "source_type": "huggingface",
                "source_repository": "org/model",
                "source_revision": "revision",
                "tag": "model-files-v1.0-timestamped-r5",
                "model_version": "1.0",
                "release_version": 5,
                "license": "Apache-2.0",
                "runtime": {
                    "default_voice": "af_test",
                    "voices": ["af_test"],
                    "voice_enrollers": enrollers,
                },
                "assets": [
                    {
                        "source": "model.onnx",
                        "name": "kokoro.onnx",
                        "role": "model",
                        "quality": "fp32",
                        "format": "onnx",
                        "size": len(model),
                        "sha256": asset_hash(model),
                    }
                ],
                "augmentations": [
                    {
                        "id": "inno-v0.2",
                        "kind": "kokoro-voicepack-tuner",
                        "build_dir": "build/inno-tuner-v0.2",
                        "declared_version": "0.2.0",
                        "source_repository": "remsky/kokoro-inno-clone-tuner",
                        "source_revision": "a" * 40,
                        "code_repository": "remsky/inno-kokoro",
                        "code_revision": "b" * 40,
                        "source_files": {},
                        "assets": [
                            {
                                "source": "inno-voicepack-v0.2.onnx",
                                "name": "inno-voicepack-v0.2.onnx",
                                "role": "model",
                                "component": "inno_voicepack",
                                "format": "onnx",
                            },
                            {
                                "source": "inno-tuner-v0.2.npz",
                                "name": "inno-tuner-v0.2.npz",
                                "role": "metadata",
                                "component": "inno_tuner",
                                "format": "numpy-npz",
                            },
                            {
                                "source": "inno-tuner-v0.2.json",
                                "name": "inno-tuner-v0.2.json",
                                "role": "metadata",
                                "component": "inno_tuner_config",
                                "format": "json",
                            },
                        ],
                    }
                ],
            }
        },
    }
    catalog_path = tmp_path / "releases.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(mirror_release, "CATALOG", catalog_path)
    monkeypatch.setattr(mirror_release, "ROOT", tmp_path)

    def fake_download(url: str, path: Path) -> None:
        path.write_bytes(model)

    monkeypatch.setattr(mirror_release, "download", fake_download)
    monkeypatch.setattr(
        "sys.argv",
        ["mirror_release.py", "v1.0", "--dist", str(tmp_path / "dist")],
    )

    assert mirror_release.main() == 0
    output = tmp_path / "dist" / "model-files-v1.0-timestamped-r5"
    manifest = json.loads(
        (output / "release-manifest.json").read_text(encoding="utf-8")
    )
    by_name = {asset["name"]: asset for asset in manifest["assets"]}
    assert by_name["inno-voicepack-v0.2.onnx"]["component"] == "inno_voicepack"
    assert by_name["inno-voicepack-v0.2.onnx"]["sha256"] == asset_hash(b"graph")
    assert "quality" not in by_name["inno-voicepack-v0.2.onnx"]
    assert by_name["inno-tuner-v0.2.npz"]["component"] == "inno_tuner"
    assert "quality" not in by_name["inno-tuner-v0.2.npz"]
    assert by_name["inno-tuner-v0.2.json"]["component"] == "inno_tuner_config"
    assert manifest["runtime"]["voice_enrollers"] == enrollers
    assert manifest["provenance"]["augmentations"][0]["id"] == "inno-v0.2"
    notes = (output / "release-notes.md").read_text(encoding="utf-8")
    assert "Voice enrollers: inno-v0.2" in notes
    assert "Base model license: Apache-2.0" in notes
    assert "VoxCeleb initialization CC BY 4.0" in notes
    assert "UniSpeech-SAT speaker-encoder weights CC BY-SA 3.0" in notes
    assert "Training-data and sample credits are in MODEL_LICENSES.md" in notes
    checksums = (output / "SHA256SUMS").read_text(encoding="utf-8")
    assert "inno-voicepack-v0.2.onnx" in checksums


def test_runtime_copies_complete_voice_metadata() -> None:
    metadata = {
        "af_test": {
            "gender": "female",
            "language": "en",
            "locale": "en-US",
            "language_label": "American English",
        },
        "am_test": {
            "gender": "male",
            "language": "en",
            "locale": "en-US",
            "language_label": "American English",
        },
    }
    runtime = mirror_release._runtime(
        {"runtime": {"voices": ["af_test", "am_test"], "voice_metadata": metadata}}
    )
    assert runtime["voice_metadata"] == metadata


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "af_test": {
                "gender": "female",
                "language": "en",
                "locale": "en-US",
                "language_label": "American English",
            }
        },
        {
            "am_test": {
                "gender": "male",
                "language": "en",
                "locale": "en-US",
                "language_label": "American English",
            },
            "outside": {
                "gender": "female",
                "language": "en",
                "locale": "en-US",
                "language_label": "American English",
            },
        },
    ],
    ids=["partial", "outside-roster"],
)
def test_runtime_rejects_incomplete_voice_metadata(metadata: dict[str, object]) -> None:
    with pytest.raises(SystemExit, match="exactly cover"):
        mirror_release._runtime(
            {"runtime": {"voices": ["af_test", "am_test"], "voice_metadata": metadata}}
        )
