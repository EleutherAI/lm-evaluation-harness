from pathlib import Path

import pytest


acp_utils = pytest.importorskip(
    "lm_eval.tasks.acpbench.gen_2shot.acp_utils",
    reason="acpbench generative tasks need the [acpbench] extra",
)


FERRY_DOMAIN = """(define (domain ferry)
  (:requirements :strips :typing)
  (:types car location - object)
  (:predicates
    (at ?c - car ?l - location)
    (at-ferry ?l - location)
    (empty-ferry)
    (not-eq ?x ?y)
    (on ?c - car)
  )
  (:action board
    :parameters (?car - car ?loc - location)
    :precondition (and (at ?car ?loc) (at-ferry ?loc) (empty-ferry))
    :effect (and (on ?car) (not (at ?car ?loc)) (not (empty-ferry)))
  )
  (:action debark
    :parameters (?car - car ?loc - location)
    :precondition (and (on ?car) (at-ferry ?loc))
    :effect (and (at ?car ?loc) (empty-ferry) (not (on ?car)))
  )
  (:action sail
    :parameters (?from - location ?to - location)
    :precondition (and (not-eq ?from ?to) (at-ferry ?from))
    :effect (and (at-ferry ?to) (not (at-ferry ?from)))
  )
)
"""

FERRY_PROBLEM = """(define (problem ferry-l4-c1)
  (:domain ferry)
  (:objects c0 - car l1 l2 l3 l4 - location)
  (:init
    (at-ferry l1)
    (empty-ferry)
    (at c0 l2)
    (not-eq l1 l2) (not-eq l1 l3) (not-eq l1 l4)
    (not-eq l2 l1) (not-eq l2 l3) (not-eq l2 l4)
    (not-eq l3 l1) (not-eq l3 l2) (not-eq l3 l4)
    (not-eq l4 l1) (not-eq l4 l2) (not-eq l4 l3)
  )
  (:goal (at c0 l4))
)
"""

LOGISTICS_DOMAIN = """(define (domain logistics-strips)
  (:requirements :strips :typing)
  (:types
    location locatable city - object
    package movable - locatable
    airport - location
    airplane truck - movable
  )
  (:predicates
    (at ?obj - locatable ?loc - location)
    (in ?obj1 - package ?obj2 - movable)
    (in-city ?obj - location ?city - city)
  )
  (:action load-truck
    :parameters (?obj - package ?truck - truck ?loc - location)
    :precondition (and (at ?truck ?loc) (at ?obj ?loc))
    :effect (and (not (at ?obj ?loc)) (in ?obj ?truck))
  )
  (:action unload-truck
    :parameters (?obj - package ?truck - truck ?loc - location)
    :precondition (and (at ?truck ?loc) (in ?obj ?truck))
    :effect (and (not (in ?obj ?truck)) (at ?obj ?loc))
  )
  (:action load-airplane
    :parameters (?obj - package ?airplane - airplane ?loc - location)
    :precondition (and (at ?obj ?loc) (at ?airplane ?loc))
    :effect (and (not (at ?obj ?loc)) (in ?obj ?airplane))
  )
  (:action unload-airplane
    :parameters (?obj - package ?airplane - airplane ?loc - location)
    :precondition (and (in ?obj ?airplane) (at ?airplane ?loc))
    :effect (and (not (in ?obj ?airplane)) (at ?obj ?loc))
  )
  (:action drive-truck
    :parameters (?truck - truck ?loc-from - location ?loc-to - location ?city - city)
    :precondition (and (at ?truck ?loc-from) (in-city ?loc-from ?city) (in-city ?loc-to ?city))
    :effect (and (not (at ?truck ?loc-from)) (at ?truck ?loc-to))
  )
  (:action fly-airplane
    :parameters (?airplane - airplane ?loc-from - airport ?loc-to - airport)
    :precondition (and (at ?airplane ?loc-from))
    :effect (and (not (at ?airplane ?loc-from)) (at ?airplane ?loc-to))
  )
)
"""

LOGISTICS_PROBLEM = """(define (problem logistics-c2-s2)
  (:domain logistics-strips)
  (:objects
    a0 - airplane
    l0-0 l1-0 - airport
    c0 c1 - city
    l0-1 l1-1 - location
    p0 - package
    t0 t1 - truck
  )
  (:init
    (at a0 l1-0)
    (at p0 l0-0)
    (at t0 l0-0)
    (at t1 l1-0)
    (in-city l0-0 c0)
    (in-city l0-1 c0)
    (in-city l1-0 c1)
    (in-city l1-1 c1)
  )
  (:goal (at p0 l1-1))
)
"""

ADL_DOMAIN = """(define (domain mini-adl)
  (:requirements :adl :typing)
  (:types
    agent location container - object
    box - container
    kind - object
  )
  (:constants special-kind - kind)
  (:predicates
    (at-agent ?a - agent ?l - location)
    (in-box ?o - object ?c - container)
    (has-kind ?o - object ?k - kind)
    (flag)
    (ready)
  )
  (:action move-distinct
    :parameters (?a - agent ?l1 - location ?l2 - location)
    :precondition (and (at-agent ?a ?l1) (not (= ?l1 ?l2)) (ready))
    :effect (and (not (at-agent ?a ?l1)) (at-agent ?a ?l2))
  )
  (:action use-special
    :parameters (?a - agent ?o - object ?b - box)
    :precondition (and (in-box ?o ?b) (or (has-kind ?o special-kind) (flag)))
    :effect (and (not (flag)) (not (in-box ?o ?b)))
  )
  (:action free-action
    :parameters (?a - agent)
    :precondition ()
    :effect (ready)
  )
)
"""

ADL_PROBLEM = """(define (problem mini-adl-p1)
  (:domain mini-adl)
  (:objects
    ag1 - agent
    loc1 loc2 - location
    box1 - box
    item1 item2 - object
  )
  (:init
    (at-agent ag1 loc1)
    (in-box item1 box1)
    (in-box item2 box1)
    (has-kind item2 special-kind)
    (ready)
  )
  (:goal (at-agent ag1 loc2))
)
"""

BLOCKSWORLD_DOMAIN = """(define (domain blocksworld-4ops)
  (:requirements :strips)
  (:predicates (clear ?x) (handempty) (holding ?x) (on ?x ?y) (ontable ?x))
  (:action pick-up
    :parameters (?ob)
    :precondition (and (clear ?ob) (ontable ?ob) (handempty))
    :effect (and (holding ?ob) (not (clear ?ob)) (not (ontable ?ob)) (not (handempty)))
  )
  (:action put-down
    :parameters (?ob)
    :precondition (holding ?ob)
    :effect (and (clear ?ob) (handempty) (ontable ?ob) (not (holding ?ob)))
  )
  (:action stack
    :parameters (?ob ?underob)
    :precondition (and (clear ?underob) (holding ?ob))
    :effect (and (handempty) (clear ?ob) (on ?ob ?underob) (not (clear ?underob)) (not (holding ?ob)))
  )
  (:action unstack
    :parameters (?ob ?underob)
    :precondition (and (on ?ob ?underob) (clear ?ob) (handempty))
    :effect (and (holding ?ob) (clear ?underob) (not (on ?ob ?underob)) (not (clear ?ob)) (not (handempty)))
  )
)
"""

BLOCKSWORLD_PROBLEM = """(define (problem bw-2)
  (:domain blocksworld-4ops)
  (:objects b1 b2)
  (:init (ontable b1) (ontable b2) (clear b1) (clear b2) (handempty))
  (:goal (on b1 b2))
)
"""


def _make_doc(domain: str, problem: str, answer: list[str], group: str) -> dict:
    return {
        "PDDL_domain": domain,
        "PDDL_problem": problem,
        "answer": answer,
        "group": group,
    }


class TestActionReachabilityEvaluator:
    def test_stored_and_unstored_unreachable_ferry_actions_score_1(self):
        """Both the stored example (sail l1 l1) and unstored (sail l4 l4) are valid unreachable actions."""
        doc = _make_doc(
            FERRY_DOMAIN, FERRY_PROBLEM, ["(sail l1 l1)"], "reachable_action_gen"
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(["(sail l1 l1)"], doc)
            == 1.0
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(["(sail l4 l4)"], doc)
            == 1.0
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(  SAIL   L4   L4  )"], doc
            )
            == 1.0
        )

    def test_unstored_unreachable_logistics_actions_including_subtypes_score_1(self):
        """Actions pruned by LP grounding (static mismatch or truck city isolation) still score 1."""
        doc = _make_doc(
            LOGISTICS_DOMAIN,
            LOGISTICS_PROBLEM,
            ["(load-truck p0 t1 l0-0)"],
            "reachable_action_gen",
        )
        # Static (in-city l1-0 c0) fails; l1-0 is subtype airport of location.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(drive-truck t0 l1-0 l0-0 c0)"], doc
            )
            == 1.0
        )
        # Truck t1 can never reach city c0's location l0-1.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(load-truck p0 t1 l0-1)"], doc
            )
            == 1.0
        )

    def test_adl_equality_disjunction_constants_and_empty_preconditions(self):
        """Supports :adl preconditions (not (= ...)), (or ...), domain constants, and empty preconditions."""
        doc = _make_doc(
            ADL_DOMAIN,
            ADL_PROBLEM,
            ["(move-distinct ag1 loc2 loc2)"],
            "reachable_action_gen",
        )
        # Unsatisfiable negated equality precondition.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(move-distinct ag1 loc1 loc1)"], doc
            )
            == 1.0
        )
        # Disjunction precondition where neither branch can hold (domain constant special-kind).
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(use-special ag1 item1 box1)"], doc
            )
            == 1.0
        )
        # Disjunction precondition where static branch holds in init -> reachable -> scores 0.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(use-special ag1 item2 box1)"], doc
            )
            == 0.0
        )
        # Reachable move-distinct action scores 0.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(move-distinct ag1 loc1 loc2)"], doc
            )
            == 0.0
        )
        # Action with empty preconditions is always applicable (reachable) -> scores 0.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(free-action ag1)"], doc
            )
            == 0.0
        )

    def test_untyped_domain_unreachable_and_reachable_actions(self):
        """Untyped domains (e.g. blocksworld) judge unstored unreachable and reachable actions."""
        doc = _make_doc(
            BLOCKSWORLD_DOMAIN,
            BLOCKSWORLD_PROBLEM,
            ["(stack b1 b1)"],
            "reachable_action_gen",
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(["(stack b2 b2)"], doc)
            == 1.0
        )
        # Single-atom precondition action that is reachable.
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(["(put-down b1)"], doc)
            == 0.0
        )

    @pytest.mark.parametrize(
        "candidate",
        [
            "(sail l1 l2)",  # immediately applicable
            "(sail l2 l3)",  # reachable after sailing l1 -> l2
            "(board c0 l2)",  # reachable after sailing l1 -> l2
        ],
    )
    def test_reachable_actions_score_0(self, candidate):
        doc = _make_doc(
            FERRY_DOMAIN, FERRY_PROBLEM, ["(sail l1 l1)"], "reachable_action_gen"
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score([candidate], doc) == 0.0
        )

    @pytest.mark.parametrize(
        "candidate",
        [
            "(fly l1 l2)",  # undeclared action
            "(sail l1 nosuchloc)",  # nonexistent object
            "(sail l1)",  # too few args
            "(sail l1 l2 l3)",  # too many args
            "(board l1 c0)",  # swapped types (location for car, car for location)
            "None",  # None when unreachable actions exist
            "",
            "()",
            "sail l4 l4",  # missing parentheses
            "(sail l4 l4",  # malformed parentheses
            "((sail l4 l4))",  # nested parentheses
            None,
        ],
    )
    def test_invalid_ferry_actions_score_0(self, candidate):
        doc = _make_doc(
            FERRY_DOMAIN, FERRY_PROBLEM, ["(sail l1 l1)"], "reachable_action_gen"
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score([candidate], doc) == 0.0
        )

    def test_supertype_for_subtype_parameter_scores_0(self):
        """Passing a supertype (location l0-1) where subtype (airport) is required is invalid."""
        doc = _make_doc(
            LOGISTICS_DOMAIN,
            LOGISTICS_PROBLEM,
            ["(load-truck p0 t1 l0-0)"],
            "reachable_action_gen",
        )
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(
                ["(fly-airplane a0 l0-1 l1-0)"], doc
            )
            == 0.0
        )

    def test_empty_answer_requires_none(self):
        doc = _make_doc(FERRY_DOMAIN, FERRY_PROBLEM, [], "reachable_action_gen")
        assert acp_utils.ActionReachabilityEvaluator().get_score(["None"], doc) == 1.0
        assert (
            acp_utils.ActionReachabilityEvaluator().get_score(["(sail l1 l1)"], doc)
            == 0.0
        )
        assert acp_utils.ActionReachabilityEvaluator().get_score([None], doc) == 0.0

    def test_get_action_preconditions_direct(self):
        """get_action_preconditions grounds declared schemas directly without LP pruning."""
        precs = acp_utils.get_action_preconditions(
            FERRY_DOMAIN, FERRY_PROBLEM, "(sail l4 l4)"
        )
        assert precs == ["(not-eq l4 l4)", "(at-ferry l4)"]
        assert (
            acp_utils.get_action_preconditions(
                ADL_DOMAIN, ADL_PROBLEM, "(free-action ag1)"
            )
            == []
        )
        assert (
            acp_utils.get_action_preconditions(
                FERRY_DOMAIN, FERRY_PROBLEM, "(sail l1 nosuchloc)"
            )
            is None
        )
        assert (
            acp_utils.get_action_preconditions(
                FERRY_DOMAIN, FERRY_PROBLEM, "(board l1 c0)"
            )
            is None
        )


class TestReachabilityEvaluator:
    def test_stored_and_unstored_unreachable_fluent_facts_score_1(self):
        """Valid unreachable fluent facts score 1 whether stored or validated via planner."""
        doc = _make_doc(
            LOGISTICS_DOMAIN,
            LOGISTICS_PROBLEM,
            ["at t1 l0-0"],
            "reachable_atom_gen",
        )
        # Stored answer.
        assert acp_utils.ReachabilityEvaluator().get_score(["(at t1 l0-0)"], doc) == 1.0
        # Unstored valid unreachable fluent fact (truck <= locatable, location).
        assert acp_utils.ReachabilityEvaluator().get_score(["(at t1 l0-1)"], doc) == 1.0
        # Extra whitespace and uppercase.
        assert (
            acp_utils.ReachabilityEvaluator().get_score(["(  AT   T1   L0-1  )"], doc)
            == 1.0
        )
        # Subtype airport <= location for t0 in city c1.
        assert acp_utils.ReachabilityEvaluator().get_score(["(at t0 l1-0)"], doc) == 1.0

    def test_zero_arity_fluent_and_domain_constants_supported(self):
        """0-arity fluent predicates and domain constants are accepted when unreachable."""
        doc = _make_doc(
            ADL_DOMAIN,
            ADL_PROBLEM,
            ["in-box box1 box1"],
            "reachable_atom_gen",
        )
        # (flag) is fluent (appears in use-special's effect), false in init, never added -> unreachable.
        assert acp_utils.ReachabilityEvaluator().get_score(["(flag)"], doc) == 1.0
        # Domain constant special-kind has sort kind <= object, and box1 has sort box <= container.
        assert (
            acp_utils.ReachabilityEvaluator().get_score(
                ["(in-box special-kind box1)"], doc
            )
            == 1.0
        )
        # (ready) holds in init -> reachable -> scores 0.
        assert acp_utils.ReachabilityEvaluator().get_score(["(ready)"], doc) == 0.0

    @pytest.mark.parametrize(
        "candidate",
        [
            "(at t1 l1-0)",  # holds in init
            "(at t1 l1-1)",  # reachable in 1 drive step
            "(at p0 l1-1)",  # reachable via airplane + truck
        ],
    )
    def test_reachable_fluent_facts_score_0(self, candidate):
        doc = _make_doc(
            LOGISTICS_DOMAIN,
            LOGISTICS_PROBLEM,
            ["at t1 l0-0"],
            "reachable_atom_gen",
        )
        assert acp_utils.ReachabilityEvaluator().get_score([candidate], doc) == 0.0

    @pytest.mark.parametrize(
        "candidate",
        [
            "(at t1 nosuchobject)",  # nonexistent object (issue #5092)
            "(at nosuchtruck l0-0)",  # nonexistent object in first arg
            "(at l0-0 t1)",  # wrong types (location for locatable, truck for location)
            "(in t1 p0)",  # wrong types (truck for package, package for movable)
            "(in-city l0-0 c1)",  # static predicate (not a fluent proposition)
            "(= l0-0 l0-1)",  # built-in equality predicate
            "(notapred t1 l0-0)",  # undeclared predicate
            "(at t1)",  # too few args
            "(at t1 l0-0 l0-1)",  # too many args
            "None",  # None when unreachable facts exist
            "",
            "()",
            "at t1 l0-1",  # missing parentheses
            "(at t1 l0-1",  # malformed parentheses
            "((at t1 l0-1))",  # nested parentheses
            None,
        ],
    )
    def test_invented_or_invalid_facts_score_0(self, candidate):
        doc = _make_doc(
            LOGISTICS_DOMAIN,
            LOGISTICS_PROBLEM,
            ["at t1 l0-0"],
            "reachable_atom_gen",
        )
        assert acp_utils.ReachabilityEvaluator().get_score([candidate], doc) == 0.0

    def test_empty_answer_requires_none(self):
        doc = _make_doc(FERRY_DOMAIN, FERRY_PROBLEM, [], "reachable_atom_gen")
        assert acp_utils.ReachabilityEvaluator().get_score(["None"], doc) == 1.0
        assert (
            acp_utils.ReachabilityEvaluator().get_score(["(at c0 nosuchobject)"], doc)
            == 0.0
        )
        assert acp_utils.ReachabilityEvaluator().get_score([None], doc) == 0.0


def test_gen_2shot_and_with_pddl_acp_utils_stay_identical():
    """Both generative task variants share identical scorer code."""
    root = Path(acp_utils.__file__).resolve().parents[1]
    gen = (root / "gen_2shot" / "acp_utils.py").read_text(encoding="utf8")
    with_pddl = (root / "gen_2shot_with_pddl" / "acp_utils.py").read_text(
        encoding="utf8"
    )
    assert gen == with_pddl
