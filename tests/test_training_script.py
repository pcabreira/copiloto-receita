import subprocess
import sys
from types import SimpleNamespace

from training.train_lora import DEFAULT_BASE, default_target_modules, dry_run, file_sha1, load_jsonl, DATA


def test_importar_o_script_nao_importa_torch():
    code = "import sys, training.train_lora; assert 'torch' not in sys.modules and 'peft' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_modulos_alvo_por_arquitetura():
    assert default_target_modules("neuralmind/bert-base-portuguese-cased") == ["query", "value"]
    assert default_target_modules("xlm-roberta-base") == ["query", "value"]
    assert default_target_modules("Qwen/Qwen2.5-0.5B") == ["q_proj", "v_proj"]


def test_dry_run_valida_dados_e_reporta_configuracao(capsys):
    args = SimpleNamespace(base_model=DEFAULT_BASE, target_modules=None, epochs=8, lr=3e-4, batch_size=32, r=16,
                           alpha=32, max_length=64, seed=42)
    info = dry_run(args)
    assert info["train"] >= 500 and info["val"] >= 100 and len(info["labels"]) == 5
    assert info["max_words_in_train"] < 30  # cabe folgado em max_length=64 tokens
    assert set(info["data_hashes"]) == {"train", "val", "test", "hard"}
    assert "base_model" in capsys.readouterr().out


def test_hash_dos_dados_muda_se_o_arquivo_muda(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text("a", encoding="utf-8")
    h1 = file_sha1(f)
    f.write_text("b", encoding="utf-8")
    assert file_sha1(f) != h1 and len(load_jsonl(DATA / "hard.jsonl")) >= 50


def test_cli_dry_run_funciona_sem_torch():
    r = subprocess.run([sys.executable, "-m", "training.train_lora", "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0 and "target_modules" in r.stdout
