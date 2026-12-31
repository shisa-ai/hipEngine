"""CPU checks for Gemma image spans at the text-backbone boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.runtime.gemma4 import _keep_mask, gemma4_image_block_ranges


def test_image_mask_is_bidirectional_only_inside_sliding_image_block():
    local = SimpleNamespace(sliding_window=3)
    global_ = SimpleNamespace(sliding_window=None)
    spans = ((2, 5), (6, 8))
    mask = _keep_mask(local, 0, 9, image_spans=spans)
    assert mask[2, 4] == 1
    assert mask[2, 5] == 0
    assert mask[4, 1] == 0
    assert mask[6, 7] == 1
    assert mask[4, 6] == 0
    assert mask[1, 2] == 0
    np.testing.assert_array_equal(
        _keep_mask(global_, 0, 9, image_spans=spans),
        np.tril(np.ones((9, 9), dtype=np.uint8)),
    )


def test_image_block_ranges_never_split_a_bidirectional_span():
    assert gemma4_image_block_ranges(18, 8, ((6, 11),)) == ((0, 6), (6, 14), (14, 18))
    assert gemma4_image_block_ranges(17, 8, ((1, 4), (9, 16))) == ((0, 8), (8, 16), (16, 17))
    assert gemma4_image_block_ranges(2, 8, ()) == ((0, 2),)
    with pytest.raises(ValueError, match="max_block"):
        gemma4_image_block_ranges(14, 4, ((1, 6),))


def test_image_mask_does_not_change_subsequent_decode_or_global_attention():
    attn = SimpleNamespace(sliding_window=4)
    spans = ((1, 4),)
    np.testing.assert_array_equal(
        _keep_mask(attn, 7, 1, image_spans=spans),
        _keep_mask(attn, 7, 1),
    )
    assert _keep_mask(attn, 2, 2, image_spans=spans)[0, 3] == 1


class ImageTokenizer:
    token_to_id = {'<|image>': 10, '<|image|>': 11, '<image|>': 12}

    def encode(self, text, *, add_special_tokens=False):
        import re
        return [self.token_to_id.get(piece, 20) for piece in re.split(
            r'(<\|image\|>|<\|image>|<image\|>)',text,
        ) if piece]


def _config(**changes):
    return SimpleNamespace(**(dict(patch_size=2, pooling_kernel_size=2, max_soft_tokens=4, output_size=4,
                                   check_grid=lambda *grid: None) | changes))


def test_each_marker_becomes_its_images_tokens_between_begin_and_end():
    from hipengine.generation.gemma4_multimodal import expand_gemma4_images
    from hipengine.generation.prompt_images import PromptImage
    square, wide = (PromptImage(np.zeros(shape, np.uint8)) for shape in ((8, 8, 3), (4, 16, 3)))
    ids, placed = expand_gemma4_images((20, 11, 20, 11, 20), (square, wide), _config(), ImageTokenizer.token_to_id)
    assert ids == (20, 10, 11, 11, 11, 11, 12, 20, 10, 11, 11, 11, 11, 12, 20)
    assert [(span.rows[0], span.rows[-1] + 1) for span in placed.spans] == [(2, 6), (9, 13)]
    with pytest.raises(ValueError, match='2 image placeholders for 1'):
        expand_gemma4_images((11, 11), (square,), _config(), ImageTokenizer.token_to_id)
    with pytest.raises(ValueError, match='lacks the image'):
        expand_gemma4_images((11,), (square,), _config(), {})


def test_plain_image_prompt_uses_chat_template_and_missing_marker_is_inserted():
    from hipengine.generation.gemma4_multimodal import gemma4_marked_prompt
    calls = []
    def render(messages):
        calls.append(messages)
        return '<|turn>user\n'+messages[0]['content']+'<turn|>\n<|turn>model\n'
    assert gemma4_marked_prompt('Describe this.',1,render).count('<|image|>') == 1
    assert calls == [[{'role':'user','content':'<|image|>\nDescribe this.'}]]
    chat = '<|turn>user\nfirst <|image|> then <|image|><turn|>\n<|turn>model\n'
    assert gemma4_marked_prompt(chat,2,lambda _: pytest.fail('rendered twice')) == chat
    with pytest.raises(ValueError,match='markers'):
        gemma4_marked_prompt('<|image|>',2,render)


def test_media_preserves_order_and_refuses_unsupported_modalities():
    from hipengine.generation.gemma4_multimodal import gemma4_media_images
    a,b = np.zeros((8,12,3),np.uint8),np.ones((12,8,3),np.uint8)
    assert gemma4_media_images(a)[0] is a
    images = gemma4_media_images({'items':[{'type':'image','data':a},{'type':'image','data':b}]})
    assert images[0] is a and images[1] is b
    with pytest.raises(NotImplementedError,match='video or audio'):
        gemma4_media_images({'items':[{'type':'video','data':a}]})
    with pytest.raises(ValueError,match='at least one'):
        gemma4_media_images({'items':[]})


def test_image_scope_clears_on_exception_and_does_not_scale_projected_rows():
    from hipengine.runtime.gemma4 import Gemma4Runner, _bf16_bits
    runner = object.__new__(Gemma4Runner)
    runner.weights = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
    runner.capacity,runner.max_block = 32,8
    row = np.array([1.5,2.5,3.5,4.5],np.float32)
    with pytest.raises(RuntimeError,match='simulated'):
        with runner.image_input({3:row},((3,4),)):
            np.testing.assert_array_equal(runner._image_embeddings[3],_bf16_bits(row))
            with pytest.raises(RuntimeError,match='already active'):
                with runner.image_input({3:row},((3,4),)):
                    pass
            raise RuntimeError('simulated failure')
    assert runner._image_embeddings is None and runner._image_spans == ()


def _image_generator(monkeypatch, *, encoded):
    from hipengine.generation.gemma4_gguf import Gemma4GGUFGenerator
    from hipengine.runtime.gemma4 import Gemma4Runner
    generator = Gemma4GGUFGenerator('/unused.gguf',None,None,context_length=64)
    generator._tokenizer = ImageTokenizer()
    generator._vision_config = _config()

    def encode(patches,positions,grid,request):
        encoded.append(grid)
        return np.full((4,4),len(encoded),np.float32)

    generator._vision_runner = SimpleNamespace(forward=encode, close=lambda: None)
    runner = object.__new__(Gemma4Runner)
    runner.weights = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
    runner.capacity,runner.max_block = 64,16
    monkeypatch.setattr(generator,'render_chat_prompt',lambda messages: '<|turn>'+messages[0]['content'])
    return generator, runner


def test_a_prompt_pass_reads_whole_images_and_only_those_among_its_tokens(monkeypatch):
    from hipengine.generation.gemma4_multimodal import gemma4_image_input
    encoded = []
    generator, runner = _image_generator(monkeypatch, encoded=encoded)
    picture = np.zeros((8,8,3),np.uint8)
    prompt = generator.image_prompt('a <|image|> b <|image|>',{'items':[
        {'type':'image','data':picture},{'type':'image','data':picture+1}]})
    assert generator.count_multimodal_tokens('color?',picture) == 8
    first, second = [(int(span.rows[0]), int(span.rows[-1])+1) for span in prompt.media.spans]
    images = generator._image_rows(prompt, None)
    with gemma4_image_input(runner, images, 0, first[0]):
        assert getattr(runner,'_image_spans',()) == () and not encoded
    with gemma4_image_input(runner, images, 0, second[0]-1):
        assert runner._image_spans == (first,) and set(runner._image_embeddings) == set(range(*first)) and len(encoded) == 1
    with gemma4_image_input(runner, images, second[0]-1, 5):
        assert runner._image_spans == (second,) and len(encoded) == 2
    assert runner._image_embeddings is None
    with gemma4_image_input(runner, None, 0, 9):
        assert not runner._image_spans


def test_images_need_bf16_kv_and_a_vision_file(monkeypatch):
    from hipengine.generation.registry import GenerationRequest
    generator, _ = _image_generator(monkeypatch, encoded=[])
    prompt = generator.image_prompt('color?',np.zeros((8,8,3),np.uint8))
    with pytest.raises(NotImplementedError,match='no bidirectional'):
        generator.validate_request(GenerationRequest(prompts=(prompt,),max_tokens=1,temperature=0,top_p=1,ignore_eos=False,
                                                     kv_storage='int8_per_token_head'))
    generator._vision_config = None
    with pytest.raises(NotImplementedError,match='mmproj'):
        generator.image_prompt('color?',np.zeros((8,8,3),np.uint8))


@pytest.mark.parametrize('chunk',[3,5,64])
def test_the_shared_loop_keeps_an_image_together_whatever_its_pieces_are(monkeypatch, chunk):
    from hipengine.generation.gemma4_resident import Gemma4ResidentModelRunner, _Row
    generator, runner = _image_generator(monkeypatch, encoded=[])
    prompt = generator.image_prompt('a <|image|> b',np.zeros((8,8,3),np.uint8))
    (begin, end), = [(int(span.rows[0]), int(span.rows[-1])+1) for span in prompt.media.spans]
    pieces = []

    def forward(tokens):
        start = sum(len(piece) for piece in pieces)
        pieces.append(tokens)
        assert runner._image_spans == (((begin,end),) if start < end and start + len(tokens) > begin else ())
        return 'logits'

    runner.forward, runner._image_spans = forward, ()
    owner = object.__new__(Gemma4ResidentModelRunner)
    row = _Row(SimpleNamespace(max_tokens=4), prompt.token_ids, runner=runner, images=generator._image_rows(prompt, None))
    owner.generator, owner._rows = generator, {7: row}
    owner._advance = lambda row, logits: setattr(row,'operation',SimpleNamespace(kind='commit',output=logits))
    for start in range(0,len(prompt),chunk):
        owner.prefill_batch(SimpleNamespace(request_ids=(7,),token_rows=(prompt.token_ids[start:start+chunk],)),commit=True)
    assert sum(pieces,()) == prompt.token_ids and row.latest == 'logits'


def test_image_attention_call_disables_causal_walk_trimming(monkeypatch):
    from tests.test_unit_gemma4_staged_prefill_integration import _forwarding_runner
    runner,config,captured,buffer,rope = _forwarding_runner(monkeypatch)
    try:
        runner._image_spans = ((1,4),)
        runner._launch_block(
            [1,2,3,4],tables={rope:(buffer(1),buffer(2))},
            masks={64:buffer(3),None:buffer(4)},kv_write_offset=0,
            key_begin_at=None,needs_logits=False,decode_phase=False,
        )
        assert not captured[0]['attention_mask_is_causal']
        assert captured[0]['window'] == 0
        assert captured[0]['prefill_attention_variants'] == ('gemma4_plain',)
        assert captured[1]['attention_mask_is_causal']
        assert captured[1]['window'] == 4
    finally:
        runner.close()


def test_public_multimodal_mtp_request_is_not_silently_downgraded():
    from hipengine import LLM, SamplingParams
    llm = object.__new__(LLM)
    llm._get_text_generator = lambda: SimpleNamespace(generate_multimodal_detailed=lambda *args: pytest.fail('downgraded'))
    with pytest.raises(NotImplementedError,match='multimodal speculative MTP'):
        llm.generate_multimodal_detailed('color?',np.zeros((8,8,3),np.uint8),SamplingParams(speculative_mtp=True))
