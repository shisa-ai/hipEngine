from hipengine.chat.reasoning import MarkerReasoningParser


def test_marker_parser_reads_the_last_marker():
    parser = MarkerReasoningParser("<t>", "</t>")
    assert parser.initially_open("prompt<t>")
    assert not parser.initially_open("prompt<t></t>")
    assert not parser.initially_open("prompt")
    assert parser.initially_open("<t>old</t> answer <t>")


def test_marker_parser_decodes_ids_when_it_can():
    parser = MarkerReasoningParser("<t>", "</t>", decode=lambda ids: "x<t>" if ids == (1, 2) else "")
    assert parser.initially_open_ids([1, 2])
    assert not MarkerReasoningParser("<t>", "</t>").initially_open_ids([1, 2])
