import asyncio
import uuid
import numpy as np
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm import SamplingParams
from vllm.inputs.data import ExplicitEncoderDecoderPrompt

async def main():
    args = AsyncEngineArgs(
        model='/app/model',
        limit_mm_per_prompt={'audio': 1},
        dtype='float16',
        enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(args)
    
    audio = np.zeros(16000, dtype=np.float32)
    prompt = ExplicitEncoderDecoderPrompt({
        'encoder_prompt': {
            'prompt': '',
            'multi_modal_data': {'audio': (audio, 16000)},
        },
        'decoder_prompt': '<|startoftranscript|><|en|><|transcribe|><|notimestamps|>',
    })
    
    params = SamplingParams(temperature=0.0, max_tokens=10)
    
    request_id = uuid.uuid4().hex
    generator = engine.generate(prompt, params, request_id)
    
    final_output = None
    async for output in generator:
        final_output = output
        
    print("Output:", final_output.outputs[0].text)

asyncio.run(main())
