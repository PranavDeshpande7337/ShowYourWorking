import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from scoring import recall, is_right


def test_identical_text_is_full_recall():
    text = 'first we halve the cost and then we subtract the money'
    assert recall(text, text, '') == 1.0


def test_unrelated_text_is_zero():
    assert recall('first we halve the total cost', 'the hikers turned back before noon', '') == 0.0


def test_words_from_the_question_are_ignored():
    q = 'how much money is john missing'
    assert recall(q, q, q) == 0.0


def test_decimal_answer_matches_whole_number():
    assert is_right('work #### 245', 'He spends $245.00 on postage.')
    assert not is_right('work #### 4', 'The answer is 5.')
