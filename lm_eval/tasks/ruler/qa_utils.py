# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License


import itertools  # noqa: I001
import logging
import random
from functools import cache

import datasets
import requests
from tqdm import tqdm

from lm_eval.tasks.ruler.common_utils import (
    DEFAULT_SEQ_LENGTHS,
    get_tokenizer,
    resolve_tokenizer_name,
    warn_on_pool_exhaustion,
)

CONFIG = {
    "tokens_to_generate": 32,
    "template": """Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: {query}""",
    "answer_prefix": """Answer:""",
}
SEED = 42
TEMPLATE = CONFIG["template"]
DOCUMENT_PROMPT = "Document {i}:\n{document}"

eval_logger = logging.getLogger(__name__)


@cache
def download_json(url) -> dict:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data = response.json()
    return data


@cache
def read_squad(
    url="https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
) -> tuple[list[dict], list[str]]:
    data = download_json(url)
    total_docs = [p["context"] for d in data["data"] for p in d["paragraphs"]]
    total_docs = sorted(set(total_docs))
    total_docs_dict = {c: idx for idx, c in enumerate(total_docs)}

    total_qas = []
    for d in data["data"]:
        more_docs = [total_docs_dict[p["context"]] for p in d["paragraphs"]]
        for p in d["paragraphs"]:
            for qas in p["qas"]:
                if not qas["is_impossible"]:
                    total_qas.append(
                        {
                            "query": qas["question"],
                            "outputs": [a["text"] for a in qas["answers"]],
                            "context": [total_docs_dict[p["context"]]],
                            "more_context": [
                                idx
                                for idx in more_docs
                                if idx != total_docs_dict[p["context"]]
                            ],
                        }
                    )

    return total_qas, total_docs


@cache
def read_hotpotqa(
    # Original host (curtis.ml.cmu.edu) is defunct; use a HF mirror pinned to an
    # immutable revision so eval inputs stay reproducible. See issue #3805.
    url="https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
) -> tuple[list[dict], list[str]]:
    data = download_json(url)
    total_docs = [f"{t}\n{''.join(p)}" for d in data for t, p in d["context"]]
    total_docs = sorted(set(total_docs))
    total_docs_dict = {c: idx for idx, c in enumerate(total_docs)}

    total_qas = []
    for d in data:
        total_qas.append(
            {
                "query": d["question"],
                "outputs": [d["answer"]],
                "context": [
                    total_docs_dict[f"{t}\n{''.join(p)}"] for t, p in d["context"]
                ],
            }
        )

    return total_qas, total_docs


def generate_input_output(
    index: int, num_docs: int, qas: list[dict], docs: list[str]
) -> tuple[str, list[str]]:
    curr_q: str = qas[index]["query"]
    curr_a: list[str] = qas[index]["outputs"]
    curr_docs: list[int] = qas[index]["context"]
    curr_more: list[int] = qas[index].get("more_context", [])
    if num_docs < len(docs):
        if (num_docs - len(curr_docs)) > len(curr_more):
            addition_docs = [
                i for i, d in enumerate(docs) if i not in curr_docs + curr_more
            ]
            all_docs = (
                curr_docs
                + curr_more
                + random.sample(
                    addition_docs, max(0, num_docs - len(curr_docs) - len(curr_more))
                )
            )
        else:
            all_docs = curr_docs + random.sample(
                curr_more, max(0, num_docs - len(curr_docs))
            )

        all_docs = [docs[idx] for idx in all_docs]
    else:
        all_docs = docs

    random.Random(SEED).shuffle(all_docs)

    context = "\n\n".join(
        [DOCUMENT_PROMPT.format(i=i + 1, document=d) for i, d in enumerate(all_docs)]
    )
    input_text = TEMPLATE.format(context=context, query=curr_q)
    return input_text, curr_a


def generate_samples(
    tokenizer,
    docs: list[str],
    qas: list[dict],
    max_seq_length: int,
    num_samples: int = 500,
    tokens_to_generate: int = 32,
    pre_samples: int = 0,
    incremental: int = 10,
    remove_newline_tab=False,
    task_name: str = "ruler_qa",
) -> list[dict]:
    write_jsons = []
    exhausted_lengths = []
    skipped = 0
    last_skip_reason = None

    # Find the perfect num_docs
    num_docs = incremental

    total_tokens = 0  # Track the total tokens generated for this example
    while total_tokens + tokens_to_generate < max_seq_length:
        input_text, answer = generate_input_output(0, num_docs, qas=qas, docs=docs)
        # Calculate the number of tokens in the example
        total_tokens = len(tokenizer(input_text + f" {answer}").input_ids)
        if total_tokens + tokens_to_generate > max_seq_length:
            num_docs -= incremental
            break

        num_docs += incremental
        if num_docs > len(docs):
            num_docs = len(docs)
            break

    # The loop above subtracts `incremental` on overflow, which lands on 0 when
    # even `incremental` documents do not fit `max_seq_length`.
    num_docs = max(num_docs, 1)

    # Generate samples
    for index in tqdm(
        range(num_samples), desc=f"Generating QA Samples | {max_seq_length}"
    ):
        # A sample has to keep every gold document for its question, so that
        # count is the floor for shrinking: below it the answer is no longer
        # supported by the context and `generate_input_output` would ask
        # `random.sample` for a negative number of documents.
        min_docs = len(qas[index + pre_samples]["context"])
        # Try progressively smaller documents sets, always ending on `min_docs`.
        # This list is finite, so it always terminates -- the previous
        # `while True` spun forever once `used_docs` reached `incremental` and
        # the `used_docs > incremental` guard stopped shrinking it.
        candidates = [
            *range(max(num_docs, min_docs), min_docs, -incremental),
            min_docs,
        ]
        sample = None
        last_error = None
        for used_docs in candidates:
            try:
                input_text, answer = generate_input_output(
                    index + pre_samples, used_docs, qas=qas, docs=docs
                )
                length = len(tokenizer(input_text).input_ids) + tokens_to_generate
                if length <= max_seq_length:
                    sample = (input_text, answer, length)
                    break
                last_error = f"{length} exceeds max_seq_length={max_seq_length}"
            except Exception as e:  # noqa: BLE001 - any failure means "try smaller"
                last_error = e

        # Bail out *before* the formatting block: on failure `input_text` and
        # `length` still hold the previous sample's values (or are unbound on
        # the first iteration), so falling through would emit a duplicate, an
        # over-length sample, or raise `UnboundLocalError`.
        if sample is None:
            skipped += 1
            last_skip_reason = last_error
            continue
        input_text, answer, length = sample
        if used_docs >= len(docs):
            exhausted_lengths.append(length)

        if remove_newline_tab:
            input_text = " ".join(
                input_text.replace("\n", " ").replace("\t", " ").strip().split()
            )

        formatted_output = {
            "index": index,
            "input": input_text,
            "outputs": answer,
            "length": length,
            "max_length": max_seq_length,
            "gen_prefix": "Answer:",
        }
        write_jsons.append(formatted_output)

    if skipped:
        eval_logger.warning(
            "Skipped %s/%s QA samples | max_seq_length=%s: their gold documents do "
            "not fit within the sequence length. Last reason: %s",
            skipped,
            num_samples,
            max_seq_length,
            last_skip_reason,
        )
    if not write_jsons:
        raise ValueError(
            f"Could not generate any QA sample at max_seq_length={max_seq_length}. "
            "It leaves no room for the prompt template, the gold documents and "
            f"{tokens_to_generate} generated tokens. Raise `max_seq_lengths` for "
            "this task."
        )
    warn_on_pool_exhaustion(task_name, max_seq_length, exhausted_lengths)
    return write_jsons


def get_dataset(
    tokenizer, docs, qas, max_seq_length=None, task_name="ruler_qa", **kwargs
) -> list[dict]:
    write_jsons = generate_samples(
        tokenizer=tokenizer,
        docs=docs,
        qas=qas,
        num_samples=500,
        tokens_to_generate=32,
        max_seq_length=max_seq_length,
        task_name=task_name,
    )
    return write_jsons


def get_qa_dataset(ds, **kwargs) -> dict[str, datasets.Dataset]:
    # Resolved before the documents are fetched, so a missing tokenizer is
    # reported immediately rather than after a large download.
    tokenizer = get_tokenizer(resolve_tokenizer_name(kwargs))
    if ds == "squad":
        qas, docs = read_squad()
    else:
        qas, docs = read_hotpotqa()
    df = (
        get_dataset(
            tokenizer=tokenizer,
            docs=docs,
            qas=qas,
            max_seq_length=seq,
            task_name="ruler_qa_squad" if ds == "squad" else "ruler_qa_hotpot",
        )
        for seq in kwargs.pop("max_seq_lengths", DEFAULT_SEQ_LENGTHS)
    )

    return {
        "test": datasets.Dataset.from_list(
            list(itertools.chain.from_iterable(df)), split=datasets.Split.TEST
        )
    }


def get_squad(**kwargs):
    return get_qa_dataset("squad", **kwargs)


def get_hotpotqa(**kwargs):
    return get_qa_dataset("hotpotqa", **kwargs)
