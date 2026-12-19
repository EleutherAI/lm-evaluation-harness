import json
from pathlib import Path

from lm_eval.tasks.mizanbench import utils


def test_mizanbench_domains_cover_all_11_disjointly():
    groups = [
        utils.SAUDI_DOMAINS,
        utils.UAE_DOMAINS,
        utils.QATAR_DOMAINS,
        utils.FORMAL_ARABIC_DOMAINS,
    ]
    union = set().union(*groups)
    assert len(union) == 11
    assert sum(len(g) for g in groups) == 11


def test_mizanbench_exact_rational_and_think_stripping():
    assert utils.verify_exact_rational("الحل...\nFINAL_ANSWER: 38,150", "38150")
    assert utils.verify_exact_rational("FINAL_ANSWER: ٣٨١٥٠", "38150")
    assert utils.verify_exact_rational(r"FINAL_ANSWER: \dfrac{3}{8}", "3/8")
    assert utils.verify_exact_rational(r"الإجابة \boxed{2520}", "2520")
    assert utils.verify_exact_rational("<think>internal CoT</think>\nFINAL_ANSWER: 2520", "2520")
    assert not utils.verify_exact_rational("<think>FINAL_ANSWER: 2520", "2520")
    assert not utils.verify_exact_rational("FINAL_ANSWER: 2521", "2520")


def test_mizanbench_ifeval_verifier():
    spec = json.dumps(
        {
            "exact_bullets": 2,
            "required_words": ["الرياض", "البيانات"],
            "forbidden_words": ["الاستيراد"],
            "exact_ending": "انتهى.",
        },
        ensure_ascii=False,
    )
    good = "<think>خطوات</think>\n- تعتمد الرياض على البيانات.\n- البيانات مهمة.\nانتهى."
    bad = "- تعتمد الرياض على البيانات مع الاستيراد.\n- نقطة ثانية.\nانتهى."
    assert utils.verify_ifeval_constraints(good, spec)
    assert not utils.verify_ifeval_constraints(bad, spec)


def test_mizanbench_process_results_and_yaml_files():
    doc_exact = {"expected": "60000", "verifier_type": "exact"}
    assert utils.process_results(doc_exact, ["FINAL_ANSWER: ٦٠٠٠٠"]) == {"exact_pass": 1.0}
    assert utils.process_results(doc_exact, ["FINAL_ANSWER: 1000"]) == {"exact_pass": 0.0}

    task_dir = Path("lm_eval/tasks/mizanbench")
    for fname in (
        "_mizanbench.yaml",
        "_default_template_yaml",
        "mizanbench_saudi.yaml",
        "mizanbench_uae.yaml",
        "mizanbench_qatar.yaml",
        "mizanbench_formal_arabic.yaml",
    ):
        assert (task_dir / fname).exists(), f"Missing {fname}"
