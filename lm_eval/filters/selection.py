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
        return map(lambda r: r[0], resps)  # noqa: C417 - preserve map error recovery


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
        return map(lambda r: r[: self.k], resps)  # noqa: C417 - preserve map error recovery


@register_filter("majority_vote")
class MajorityVoteFilter(Filter):
    def __init__(
        self,
        ignore: list[str] | None = None,
        regexes_to_ignore: list[str] | None = None,
    ) -> None:
        """
        Args:
            ignore: Raw values to exclude from voting. If all responses are
                ignored, return the first original response.
            regexes_to_ignore: Patterns to remove from vote keys, in order, as
                in exact_match. Return the winning key's first original spelling.

        Both options are disabled by default. Ties use first surviving appearance.
        """
        self.ignore = ignore or []
        self.regexes_to_ignore = regexes_to_ignore or []

    def apply(self, resps, docs):
        """
        Each entry of `resps` is a list of model responses.
        We select the response that occurs most frequently in each entry of `resps`.
        """

        def select_majority(resp):
            counts = Counter()
            originals = {}
            for value in resp:
                if value in self.ignore:
                    continue
                key = value
                for pattern in self.regexes_to_ignore:
                    key = re.sub(pattern, "", key)
                counts[key] += 1
                originals.setdefault(key, value)
            if not counts and resp and self.ignore:
                return resp[0]
            # Counter preserves insertion order, including when counts tie.
            return originals[counts.most_common(1)[0][0]]

        return map(lambda r: [select_majority(r)], resps)  # noqa: C417 - preserve map error recovery
