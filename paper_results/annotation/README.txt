BLIND RE-ANNOTATION OF UNIFIEDBENCH CONTRACTS
=============================================

Each file in contracts/ is one Solidity contract under an anonymous ID. Comments
were removed. Every contract was labelled by its source as having one weakness of
the six classes below. Without looking at key.csv, decide for each contract which
ONE class best describes its weakness.

Classes (DASP / SWC):
  access_control             missing or wrong authorisation: unprotected
                             selfdestruct/ownership/initialisation, tx.origin
                             authentication, default (public) visibility
                             (SWC-105, 106, 108, 112, 115)
  arithmetic                 integer overflow or underflow (SWC-101)
  front_running              transaction-order dependence: the outcome depends on
                             transaction ordering, e.g. races on prices, answers,
                             approvals (SWC-114)
  reentrancy                 state updated after an external call that can call back
                             (SWC-107)
  time_manipulation          logic that depends on block.timestamp / now in an
                             exploitable way (SWC-116)
  unchecked_low_level_calls  return value of call/send/delegatecall not checked
                             (SWC-104)
  none_of_these              you find no weakness of these six classes

Fill in your own sheet only (sheet_annotator1.csv or sheet_annotator2.csv):
  label        one of the seven values above, spelled exactly
  confidence   1 = guess, 2 = fairly sure, 3 = sure
  second       optional: a second class that is also present
  notes        optional: function name or line that decided it
Work independently: do not discuss contracts with the other annotator until both
sheets are complete. Then run:  python make_annotation_sample.py score
