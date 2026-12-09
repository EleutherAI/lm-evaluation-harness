import re
from collections import Counter

from lm_eval.api.filter import Filter
from lm_eval.api.registry import register_filter


# TODO: implement "arg_max" filter. either it should take in an arbitrary "scoring"/reward function
# that takes an input and returns a scalar and then should select the max reward,
# or should implement different filters for different ways of handling a reward model's inference.


@register_filter("take_first")
class TakeFirstFilter(Filter):
    def __init__(self) -> None:
        """
        Can define custom behavior here, if an individual instantiation of a Filter class should have state.
        """

    def apply(self, resps, docs):
        """
        Assuming each entry of `resps` is a list of model responses, we discard all but the first response.
        """
        return map(lambda r: r[0], resps)


@register_filter("take_first_k")
class TakeKFilter(Filter):
    def __init__(self, **kwargs) -> None:
        self.k = kwargs.pop("k")

        super().__init__(**kwargs)

    def apply(self, resps, docs):
        # need resp to be subscriptable to check below
        resps = list(resps)
        # check we have at least k responses per doc, else we can't take the first k
        assert len(resps[0]) >= self.k, (
            f"Need at least {self.k} responses per doc to take first {self.k}, but got {len(resps[0])} only! Please increase TaskConfig.repeats ."
        )
        return map(lambda r: r[: self.k], resps)


@register_filter("majority_vote")
class MajorityVoteFilter(Filter):
    def __init__(self, **kwargs) -> None:
        """
        Can define custom behavior here, if an individual instantiation of a Filter class should have state.

        Args:
            ignore: optional list of raw values to drop before voting.
            regexes_to_ignore: optional list of regex patterns applied to each
                value before voting, matching the task metric's own equivalence
                (e.g. gsm8k-cot's `regexes_to_ignore`).
        """
        self.ignore = kwargs.pop("ignore", None) or []
        self.regexes_to_ignore = kwargs.pop("regexes_to_ignore", None) or []
        super().__init__(**kwargs)

    def _normalize(self, value: str) -> str:
        for pattern in self.regexes_to_ignore:
            value = re.sub(pattern, "", value)
        return value

    def apply(self, resps, docs):
        """
        Each entry of `resps` is a list of model responses.
        We select the response that occurs most frequently in each entry of `resps`.
        """

        def select_majority(resp):
            counts = Counter()
            first_value = {}
            first_index = {}
            for index, value in enumerate(resp):
                if value in self.ignore:
                    continue
                key = self._normalize(value)
                counts[key] += 1
                if key not in first_value:
                    first_value[key] = value
                    first_index[key] = index
            if not counts:
                if not resp:
                    # Preserve the pre-existing IndexError for an empty sample
                    # list; only an all-ignored non-empty list gets the fallback.
                    return Counter(resp).most_common(1)[0][0]
                return "[invalid]"
            # Ties go to the bucket that appeared first in the sample list.
            winner = max(counts, key=lambda key: (counts[key], -first_index[key]))
            return first_value[winner]

        return map(lambda r: [select_majority(r)], resps)
