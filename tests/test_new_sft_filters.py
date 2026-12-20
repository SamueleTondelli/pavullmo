"""Offline unit tests for row-filtered SFT downloads, content filters, Dromedario-3, and Nemotron-v2."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm

_ROOT = Path(__file__).resolve().parents[1]
_DATASET_DIR = _ROOT / "src" / "dataset"
_SFT_DIR = _DATASET_DIR / "sft-dataset"
for _p in (str(_SFT_DIR), str(_DATASET_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import download_sft_dataset  # noqa: E402
import filter_dromedario_sft  # noqa: E402
import filter_nemotron_sft  # noqa: E402
import sft_content_filters  # noqa: E402
import tokenize_sft  # noqa: E402

download_hf_dataset = download_sft_dataset.download_hf_dataset


def _train_tiny_sft_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao come stai oggi tutto bene grazie mille per la tua risposta in italiano.",
        "Spiegami come funziona la fotosintesi clorofilliana nelle piante verdi.",
        "La cucina italiana e famosa nel mondo per la pasta e i piatti tradizionali.",
        "Sei un assistente AI utile, accurato e naturale nelle conversazioni.",
        "Il codice fiscale si richiede presso gli uffici competenti o online.",
    ] * 20
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = root / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=380,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        user_defined_symbols=["<system>", "<user>", "<assistant>"],
    )
    return root / "tokenizer.model"


def _conv(user: str, assistant: str, system: str | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": assistant})
    return msgs


class DownloadFilteredParquetTests(unittest.TestCase):
    def test_cli_requires_filter_column_and_value_together(self) -> None:
        with self.assertRaises(SystemExit):
            download_sft_dataset.parse_args(["--filter-column", "lang_orig"])
        with self.assertRaises(SystemExit):
            download_sft_dataset.parse_args(["--filter-value", "it"])

    def test_include_forwards_in_standard_mode(self) -> None:
        args = download_sft_dataset.parse_args(
            [
                "--repo-id",
                "nvidia/Nemotron-Post-Training-Dataset-v2",
                "--include",
                "*multilingual_it*.parquet",
                "--output-dir",
                "/tmp/nemotron-test",
            ]
        )
        captured: dict[str, object] = {}

        def fake_download(ns):
            captured["ns"] = ns
            return 0

        with (
            patch.object(download_hf_dataset, "download_dataset", side_effect=fake_download),
            patch.object(download_sft_dataset, "inspect_downloaded_dataset", return_value={}),
        ):
            rc = download_sft_dataset.download_sft_dataset(args)
        self.assertEqual(rc, 0)
        self.assertEqual(captured["ns"].include, ["*multilingual_it*.parquet"])

    def test_row_filtered_parquet_download_resumes_and_cleans_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_dir = root / "remote"
            remote_data = remote_dir / "data"
            remote_data.mkdir(parents=True)
            out_dir = root / "out"
            cache_dir = root / "cache"

            msg_type = pa.list_(
                pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())])
            )
            schema = pa.schema(
                [
                    pa.field("id", pa.string()),
                    pa.field("lang_orig", pa.large_string()),
                    pa.field("messages_orig", msg_type),
                    pa.field("messages_transl", msg_type),
                    pa.field("flags", pa.list_(pa.string())),
                ]
            )
            shard0 = remote_data / "train-00000.parquet"
            shard1 = remote_data / "train-00001.parquet"
            shard2 = remote_data / "train-00002.parquet"

            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": "r1",
                            "lang_orig": "it",
                            "messages_orig": _conv("Ciao come stai?", "Tutto bene, grazie!"),
                            "messages_transl": None,
                            "flags": [],
                        },
                        {
                            "id": "r2",
                            "lang_orig": "en",
                            "messages_orig": _conv("Hello!", "Hi there!"),
                            "messages_transl": _conv("Ciao!", "Salve!"),
                            "flags": [],
                        },
                        {
                            "id": "r3",
                            "lang_orig": None,
                            "messages_orig": _conv("Hola!", "Hola!"),
                            "messages_transl": None,
                            "flags": [],
                        },
                    ],
                    schema=schema,
                ),
                shard0,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": "r4",
                            "lang_orig": "fr",
                            "messages_orig": _conv("Bonjour", "Salut"),
                            "messages_transl": None,
                            "flags": [],
                        }
                    ],
                    schema=schema,
                ),
                shard1,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": "r5",
                            "lang_orig": "it",
                            "messages_orig": _conv("Dimmi una ricetta.", "Pasta al pomodoro."),
                            "messages_transl": None,
                            "flags": [],
                        }
                    ],
                    schema=schema,
                ),
                shard2,
            )

            plans = []
            for p in (shard0, shard1, shard2):
                rel = p.relative_to(remote_dir).as_posix()
                plans.append(
                    download_hf_dataset.RepoFilePlan(
                        rel_path=rel,
                        size=p.stat().st_size,
                        lfs_sha256=download_hf_dataset.sha256_file(p),
                    )
                )
            repo_plan = download_hf_dataset.RepoDiscoveryPlan(
                repo_id="sapienzanlp/dromedario-3-sft-dataset",
                requested_revision="main",
                pinned_sha="abc123def456",
                finalized=True,
                top_manifest=None,
                chunk_manifests={},
                metadata_files=[],
                data_files=plans,
            )

            download_calls: list[str] = []

            def fake_hf_download(*, rel_path: str, local_dir: Path, **_kwargs) -> Path:
                download_calls.append(rel_path)
                dst = local_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(remote_dir / rel_path, dst)
                return dst

            args = download_sft_dataset.parse_args(
                [
                    "--repo-id",
                    "sapienzanlp/dromedario-3-sft-dataset",
                    "--output-dir",
                    str(out_dir),
                    "--cache-dir",
                    str(cache_dir),
                    "--filter-column",
                    "lang_orig",
                    "--filter-value",
                    "it",
                ]
            )
            with (
                patch.object(download_hf_dataset, "resolve_token", return_value=None),
                patch.object(download_hf_dataset, "discover_repo_plan", return_value=repo_plan),
                patch.object(download_hf_dataset, "_hf_download_with_retries", side_effect=fake_hf_download),
            ):
                rc = download_sft_dataset.download_sft_dataset(args)

            self.assertEqual(rc, 0)
            self.assertEqual(len(download_calls), 3)
            self.assertTrue((out_dir / "data/train-00000.parquet").is_file())
            self.assertFalse((out_dir / "data/train-00001.parquet").exists())
            self.assertTrue((out_dir / "data/train-00002.parquet").is_file())
            self.assertEqual(list(cache_dir.glob("sft-raw-shard-*")), [])

            inspection = json.loads((out_dir / "download_inspection.json").read_text(encoding="utf-8"))
            self.assertEqual(inspection["total_rows"], 2)
            self.assertEqual(inspection["data_file_count"], 2)

            # Re-run: all shards should be skipped via .filtered_download_state.json
            download_calls.clear()
            with (
                patch.object(download_hf_dataset, "resolve_token", return_value=None),
                patch.object(download_hf_dataset, "discover_repo_plan", return_value=repo_plan),
                patch.object(download_hf_dataset, "_hf_download_with_retries", side_effect=fake_hf_download),
            ):
                rc2 = download_sft_dataset.download_sft_dataset(args)
            self.assertEqual(rc2, 0)
            self.assertEqual(download_calls, [])

            # Test OR combination: lang_orig == 'it' OR messages_transl IS NOT NULL
            out_or = root / "out_or"
            args_or = download_sft_dataset.parse_args(
                [
                    "--repo-id",
                    "sapienzanlp/dromedario-3-sft-dataset",
                    "--output-dir",
                    str(out_or),
                    "--cache-dir",
                    str(cache_dir),
                    "--filter-column",
                    "lang_orig",
                    "--filter-value",
                    "it",
                    "--non-null-column",
                    "messages_transl",
                    "--filter-combine",
                    "or",
                ]
            )
            with (
                patch.object(download_hf_dataset, "resolve_token", return_value=None),
                patch.object(download_hf_dataset, "discover_repo_plan", return_value=repo_plan),
                patch.object(download_hf_dataset, "_hf_download_with_retries", side_effect=fake_hf_download),
            ):
                rc3 = download_sft_dataset.download_sft_dataset(args_or)
            self.assertEqual(rc3, 0)
            insp_or = json.loads((out_or / "download_inspection.json").read_text(encoding="utf-8"))
            self.assertEqual(insp_or["total_rows"], 3)


class ContentFilterUnitTests(unittest.TestCase):
    def test_nemotron_control_system_and_think_helpers(self) -> None:
        self.assertTrue(sft_content_filters.is_nemotron_control_system_prompt("detailed thinking on"))
        self.assertTrue(sft_content_filters.is_nemotron_control_system_prompt("  Detailed Thinking Off. "))
        self.assertTrue(sft_content_filters.is_nemotron_control_system_prompt("/no_think"))
        self.assertFalse(
            sft_content_filters.is_nemotron_control_system_prompt("Sei un assistente italiano utile.")
        )

        cleaned_sys, mod_empty = sft_content_filters.clean_nemotron_system_prompt("")
        self.assertEqual((cleaned_sys, mod_empty), ("", True))
        cleaned_sys2, mod_dir = sft_content_filters.clean_nemotron_system_prompt(
            "/no_think\nSei un assistente utile."
        )
        self.assertEqual((cleaned_sys2, mod_dir), ("Sei un assistente utile.", True))
        cleaned_sys3, mod_keep = sft_content_filters.clean_nemotron_system_prompt(
            "Sei un assistente italiano utile."
        )
        self.assertEqual((cleaned_sys3, mod_keep), ("Sei un assistente italiano utile.", False))

        cleaned, err = sft_content_filters.strip_think_blocks(
            "<think>\nRagionamento interno passo passo.\n</think>\n\nEcco la risposta finale."
        )
        self.assertIsNone(err)
        self.assertEqual(cleaned, "Ecco la risposta finale.")

        cleaned_implicit, err_implicit = sft_content_filters.strip_think_blocks(
            "Ragionamento implicito iniziale.\n</think>\n\nRisposta finale."
        )
        self.assertIsNone(err_implicit)
        self.assertEqual(cleaned_implicit, "Risposta finale.")

        _, err_unclosed = sft_content_filters.strip_think_blocks("<think>Testo troncato senza chiusura")
        self.assertEqual(err_unclosed, "unclosed_think")

        _, err_empty = sft_content_filters.strip_think_blocks("<think>Solo pensiero</think>   ")
        self.assertEqual(err_empty, "empty_after_think_strip")

    def test_true_positives_code_math_stem_and_non_italian(self) -> None:
        samples = [
            ("code", _conv("Come ordino una lista?", "Usa questo:\n```python\nsorted(items)\n```")),
            ("code", _conv("Esempio veloce", "```\ndef somma(a, b):\n    return a + b;\n```")),
            ("code", _conv("Scrivi una funzione in Python per invertire una stringa.", "Certo, usa lo slicing.")),
            ("code", _conv("Ho un Traceback ValueError con numpy e pandas, big-O O(n log n)?", "Controlla i tipi.")),
            ("math", _conv("Quanto fa?", "Abbiamo \\frac{a}{b} e quindi \\boxed{42}.")),
            ("math", _conv("Spiega", "\\[ x^2 + 3x + 2 = 0 \\]")),
            ("math", _conv("Trova x", "Se $x^2 + 1 = 5$ allora $x = 2$.")),
            ("math", _conv("Risolvi l'equazione di secondo grado per trovare il valore di x.", "Usa la formula.")),
            ("math", _conv("Calcola passo passo", "12 + 8 = 20\n20 * 3 = 60\n60 - 5 = 55")),
            (
                "stem_calc",
                _conv(
                    "Calcola l'accelerazione di un corpo che passa da 10 m/s a 30 m/s.",
                    "L'accelerazione risulta 4.0 m/s^2 usando 20 m/s.",
                ),
            ),
            (
                "non_italian",
                _conv(
                    "Please write a long detailed historical summary about the Roman Empire and its provinces in Europe.",
                    "The Roman Empire was one of the largest civilizations in ancient history, spanning across Europe and the Mediterranean with extensive administrative systems.",
                ),
            ),
            (
                "non_italian",
                _conv(
                    "请用中文详细解释一下什么是机器学习以及它在日常生活中的应用。",
                    "机器学习是人工智能的一个重要分支，它让计算机能够从数据中学习规律并做出预测。",
                ),
            ),
        ]
        for expected_cat, msgs in samples:
            res = sft_content_filters.classify_conversation(msgs)
            self.assertTrue(res.rejected, f"Expected reject ({expected_cat}) for {msgs}, got {res}")
            self.assertEqual(res.category, expected_cat, f"Wrong category for {msgs}: {res}")

    def test_true_negatives_and_false_positive_traps(self) -> None:
        traps = [
            _conv("Qual e la capitale d'Italia?", "Roma."),
            _conv("Ciao! Come posso aiutarti oggi?", "Ciao! Dimmi pure di cosa hai bisogno."),
            _conv(
                "Come funziona il codice fiscale e il codice della strada in Italia?",
                "Il codice fiscale identifica i cittadini; il codice civile e il codice della strada regolano norme diverse.",
            ),
            _conv(
                "Qual e la funzione del parlamento nel sistema politico italiano?",
                "Il programma televisivo di ieri parlava del programma elettorale e del sistema sanitario.",
            ),
            _conv(
                "Spiegami la fotosintesi clorofilliana nelle piante.",
                "La radice della pianta assorbe acqua mentre le foglie usano la luce solare; anche il sistema immunitario delle piante e interessante.",
            ),
            _conv(
                "Quanto costa il biglietto?",
                "Il biglietto base costa $100 oggi e $25.50 con lo sconto, oppure circa il 20% in meno rispetto al 1945.",
            ),
            _conv(
                "Qual e la differenza tra pane integrale e farina bianca?",
                "Il pane integrale conserva la crusca e supera il limite di velocita della digestione lenta, molto meglio sui social media della cucina.",
            ),
        ]
        for msgs in traps:
            res = sft_content_filters.classify_conversation(msgs)
            self.assertFalse(res.rejected, f"False positive on trap {msgs}: {res}")


class DromedarioAndNemotronFilterTests(unittest.TestCase):
    def test_filter_dromedario_sft_end_to_end_and_tokenize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            raw_dir = root / "dromedario_raw"
            raw_dir.mkdir()

            rows: list[dict] = []
            # 120 valid rows: half native Italian (lang_orig='it'), half translated (lang_orig='en')
            for i in range(60):
                rows.append(
                    {
                        "source": "aya_it",
                        "task": "Open Question Answering",
                        "domain": "History",
                        "lang_orig": "it",
                        "flags": [],
                        "messages_orig": _conv(
                            f"Raccontami un fatto storico interessante numero {i} su Roma.",
                            f"Ecco un aneddoto storico numero {i} sull'antica Roma e la sua cultura.",
                            system="Sei un assistente AI italiano molto utile.",
                        ),
                        "messages_transl": None,
                    }
                )
                rows.append(
                    {
                        "source": "oasst1",
                        "task": "Creative Writing",
                        "domain": "Cooking",
                        "lang_orig": "en",
                        "flags": [],
                        "messages_orig": _conv("Tell me a recipe.", "Here is a pasta recipe."),
                        "messages_transl": _conv(
                            f"Dammi una ricetta tradizionale italiana numero {i}.",
                            f"Prepara un buon piatto numero {i} con pomodoro fresco e basilico.",
                            system="Sei un assistente AI italiano molto utile.",
                        ),
                    }
                )
            # Duplicate of row 0
            rows.append(dict(rows[0]))
            # Flagged row -> dropped
            rows.append(
                {
                    "source": "aya_it",
                    "task": "QA",
                    "domain": "Culture",
                    "lang_orig": "it",
                    "flags": ["truncation_discarded"],
                    "messages_orig": _conv("Ciao", "Ciao!"),
                    "messages_transl": None,
                }
            )
            # Missing Italian translation -> dropped
            rows.append(
                {
                    "source": "oasst1",
                    "task": "QA",
                    "domain": "Culture",
                    "lang_orig": "en",
                    "flags": [],
                    "messages_orig": _conv("English only", "Yes"),
                    "messages_transl": None,
                }
            )
            # Excluded by source / task / domain
            rows.append(
                {
                    "source": "ai2-adapt/gsm8k_converted",
                    "task": "Math",
                    "domain": "General",
                    "lang_orig": "it",
                    "flags": [],
                    "messages_orig": _conv("Quanto fa?", "42"),
                    "messages_transl": None,
                }
            )
            rows.append(
                {
                    "source": "tulu_mix",
                    "task": "Program Execution",
                    "domain": "General",
                    "lang_orig": "it",
                    "flags": [],
                    "messages_orig": _conv("Esegui", "Output 1"),
                    "messages_transl": None,
                }
            )
            rows.append(
                {
                    "source": "tulu_mix",
                    "task": "Question Answering",
                    "domain": "Computer Science",
                    "lang_orig": "it",
                    "flags": [],
                    "messages_orig": _conv("Cosa e un bit?", "Un bit e 0 o 1."),
                    "messages_transl": None,
                }
            )
            # Generic domain="General" with empty leading system prompt -> kept (empty system stripped)
            rows.append(
                {
                    "source": "tulu_mix",
                    "task": "General Chat",
                    "domain": "General",
                    "lang_orig": "it",
                    "flags": [],
                    "messages_orig": _conv(
                        "Dimmi un proverbio italiano famoso.",
                        "Chi dorme non piglia pesci.",
                        system="",
                    ),
                    "messages_transl": None,
                }
            )
            # Generic domain="General" but content is Python code -> caught by content fallback!
            rows.append(
                {
                    "source": "tulu_mix",
                    "task": "General Chat",
                    "domain": "General",
                    "lang_orig": "it",
                    "flags": [],
                    "messages_orig": _conv(
                        "Scrivi un esempio veloce.",
                        "Ecco:\n```python\nprint('ciao')\n```",
                    ),
                    "messages_transl": None,
                }
            )

            pq.write_table(pa.Table.from_pylist(rows), raw_dir / "train-00000.parquet")

            out_dir = root / "dromedario_out"
            meta = filter_dromedario_sft.filter_dromedario_sft(
                input_path=raw_dir,
                output_dir=out_dir,
                val_fraction=0.1,
                test_fraction=0.1,
                workers=2,
                batch_size=32,
            )
            self.assertEqual(meta["counts"]["kept"], 121)
            self.assertEqual(meta["counts"]["empty_system_prompts_stripped"], 1)
            self.assertEqual(meta["counts"]["duplicates_removed"], 1)
            self.assertEqual(meta["counts"]["dropped_flagged"], 1)
            self.assertEqual(meta["counts"]["missing_italian_messages"], 1)
            self.assertEqual(meta["counts"]["excluded_by_source"], 1)
            self.assertEqual(meta["counts"]["excluded_by_task"], 1)
            self.assertEqual(meta["counts"]["excluded_by_domain"], 1)
            self.assertEqual(meta["counts"]["excluded_by_content_code"], 1)
            self.assertEqual(meta["used_message_columns"]["messages_orig"], 61)
            self.assertEqual(meta["used_message_columns"]["messages_transl"], 60)
            self.assertTrue((out_dir / "audit_samples.json").is_file())

            tok_out = root / "tok_drom"
            tokenize_sft.main(
                [
                    "--dataset-dir",
                    str(out_dir),
                    "--output-dir",
                    str(tok_out),
                    "--tokenizer",
                    str(tok_path),
                    "--context-length",
                    "512",
                ]
            )
            tok_meta = json.loads((tok_out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(s["examples"] for s in tok_meta["splits"].values()), 121)

    def test_filter_nemotron_sft_end_to_end_and_tokenize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            raw_dir = root / "nemotron_raw"
            raw_dir.mkdir()

            rows: list[dict] = []
            # 120 valid Italian rows (half with control sys prompt + <think>, half with real system prompt)
            for i in range(60):
                rows.append(
                    {
                        "category": "multilingual_it",
                        "reasoning": "on",
                        "generator": "DeepSeek-R1",
                        "messages": _conv(
                            f"Spiegami brevemente una curiosita culturale italiana numero {i} sulla musica.",
                            f"<think>Devo spiegare la curiosita numero {i} in italiano.</think>\n\nLa musica italiana numero {i} ha radici antiche e ricche.",
                            system="detailed thinking on",
                        ),
                    }
                )
                rows.append(
                    {
                        "category": "multilingual_it",
                        "reasoning": "off",
                        "generator": "Qwen",
                        "messages": _conv(
                            f"Racconta una tradizione culinaria numero {i} del nord Italia.",
                            f"La tradizione culinaria numero {i} valorizza ingredienti locali e stagionali.",
                            system="Sei un assistente esperto di cultura italiana.",
                        ),
                    }
                )
            # Reasoning-on/off duplicate of the same long single-turn prompt -> collapsed by prompt dedup!
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "DeepSeek-R1",
                    "messages": _conv(
                        "Spiegami brevemente una curiosita culturale italiana numero 0 sulla musica.",
                        "Una risposta diversa ma sullo stesso identico prompt lungo!",
                        system="detailed thinking off",
                    ),
                }
            )
            # Empty leading system prompt (common in Nemotron multilingual_it) + implicit-open </think> -> kept!
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "on",
                    "generator": "DeepSeek-R1",
                    "messages": _conv(
                        "Parlami brevemente del Rinascimento italiano.",
                        "Ragionamento implicito prima della chiusura.\n</think>\n\nIl Rinascimento italiano fu un periodo di grande fioritura culturale.",
                        system="",
                    ),
                }
            )
            # Short multi-turn greetings should NOT collide in prompt dedup
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv("Ciao!", "Ciao, come stai oggi?"),
                }
            )
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv("Ciao!", "Buongiorno! Come posso esserti utile?"),
                }
            )
            # Unclosed <think> -> dropped
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "on",
                    "generator": "DeepSeek-R1",
                    "messages": _conv("Ciao", "<think>Troncato senza fine"),
                }
            )
            # Empty after think strip -> dropped
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "on",
                    "generator": "DeepSeek-R1",
                    "messages": _conv("Ciao", "<think>Solo pensiero</think>   "),
                }
            )
            # Code / Math / STEM / Non-Italian -> dropped by content filter
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv("Funzione?", "```python\ndef f(x):\n    return x\n```"),
                }
            )
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv("Risolvi", "Usiamo \\frac{1}{2} e otteniamo \\boxed{0.5}."),
                }
            )
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv(
                        "Calcola l'accelerazione da 0 m/s a 20 m/s.",
                        "L'accelerazione media vale 5.0 m/s^2 con massa 2 kg.",
                    ),
                }
            )
            rows.append(
                {
                    "category": "multilingual_it",
                    "reasoning": "off",
                    "generator": "Qwen",
                    "messages": _conv(
                        "Please explain in detail how medieval European guilds organized trade, prices, standards, and craftsmanship across growing cities.",
                        "Medieval guilds regulated prices, product quality standards, and apprenticeships across European towns for centuries, shaping urban commerce and local political influence.",
                    ),
                }
            )

            pq.write_table(pa.Table.from_pylist(rows), raw_dir / "multilingual_it-00000.parquet")

            out_strip = root / "nemotron_strip"
            meta_strip = filter_nemotron_sft.filter_nemotron_sft(
                input_path=raw_dir,
                output_dir=out_strip,
                reasoning_mode="strip",
                val_fraction=0.1,
                test_fraction=0.1,
                workers=2,
                batch_size=32,
            )
            self.assertEqual(meta_strip["counts"]["kept"], 123)
            self.assertEqual(meta_strip["counts"]["empty_system_prompts_stripped"], 1)
            self.assertEqual(meta_strip["counts"]["nemotron_control_system_prompts_stripped"], 60)
            self.assertEqual(meta_strip["counts"]["think_blocks_stripped"], 61)
            self.assertEqual(meta_strip["counts"]["prompt_duplicates_removed"], 1)
            self.assertEqual(meta_strip["counts"]["unclosed_think"], 1)
            self.assertEqual(meta_strip["counts"]["empty_after_think_strip"], 1)
            self.assertEqual(meta_strip["counts"]["excluded_by_content_code"], 1)
            self.assertEqual(meta_strip["counts"]["excluded_by_content_math"], 1)
            self.assertEqual(meta_strip["counts"]["excluded_by_content_stem_calc"], 1)
            self.assertEqual(meta_strip["counts"]["excluded_by_content_non_italian"], 1)
            # Verify control/empty system prompts were stripped before system_prompt_dropped accounting
            self.assertEqual(meta_strip["counts"]["rows_with_system_prompt"], 60)

            # Check audit_samples.json exists and contains rejected categories
            audit = json.loads((out_strip / "audit_samples.json").read_text(encoding="utf-8"))
            self.assertIn("excluded_by_content_code", audit["rejected_samples"])
            self.assertIn("excluded_by_content_math", audit["rejected_samples"])

            # Verify --reasoning-mode off-only drops reasoning="on" rows
            out_off = root / "nemotron_off"
            meta_off = filter_nemotron_sft.filter_nemotron_sft(
                input_path=raw_dir,
                output_dir=out_off,
                reasoning_mode="off-only",
                val_fraction=0.1,
                test_fraction=0.1,
                workers=1,
            )
            self.assertEqual(meta_off["counts"]["excluded_reasoning_on"], 63)
            self.assertEqual(meta_off["counts"]["kept"], 63)

            # End-to-end tokenization via tokenize_sft.main
            tok_out = root / "tok_nem"
            tokenize_sft.main(
                [
                    "--dataset-dir",
                    str(out_strip),
                    "--output-dir",
                    str(tok_out),
                    "--tokenizer",
                    str(tok_path),
                    "--context-length",
                    "512",
                ]
            )
            tok_meta = json.loads((tok_out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(s["examples"] for s in tok_meta["splits"].values()), 123)

    def test_empty_split_error_includes_counts_and_writes_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "bad_raw"
            raw_dir.mkdir()
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "category": "multilingual_it",
                            "reasoning": "off",
                            "generator": "Qwen",
                            "messages": [{"role": "user", "content": "Solo user"}],
                        }
                    ]
                ),
                raw_dir / "bad.parquet",
            )
            out_dir = root / "bad_out"
            with self.assertRaises(ValueError) as ctx:
                filter_nemotron_sft.filter_nemotron_sft(
                    input_path=raw_dir,
                    output_dir=out_dir,
                    workers=1,
                )
            msg = str(ctx.exception)
            self.assertIn("invalid_structure", msg)
            self.assertIn("invalid_structure_breakdown", msg)
            self.assertTrue((out_dir / "audit_samples.json").is_file())


if __name__ == "__main__":
    unittest.main()
