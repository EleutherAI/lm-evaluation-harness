from unittest.mock import Mock

from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM, hash_args


def test_response_cache_uses_one_lookup_per_request(tmp_path, monkeypatch):
    model = Mock()
    model.loglikelihood.return_value = [(-2.0, False)]
    attr = "loglikelihood"
    requests = [Instance(attr, {}, ("context", str(i)), i) for i in range(3)]
    wrapper = CachingLM(model, str(tmp_path / "responses.sqlite"))
    with wrapper.dbdict as db:
        for request in requests[::2]:
            db[hash_args(attr, request.args)] = (-1.0, True)
        db.commit()
        select = Mock(wraps=db.conn.select_one)
        monkeypatch.setattr(db.conn, "select_one", select)

        assert wrapper.loglikelihood(requests) == [
            (-1.0, True),
            (-2.0, False),
            (-1.0, True),
        ]
        lookups = [
            call for call in select.call_args_list if "WHERE key = ?" in call.args[0]
        ]
        assert len(lookups) == len(requests)
        model.loglikelihood.assert_called_once_with(requests[1:2])
