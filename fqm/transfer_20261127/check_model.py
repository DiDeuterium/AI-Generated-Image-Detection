"""Check exported raw-pixel architecture against the existing model, with identical RGB views."""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'fqm'))
sys.path.insert(1, str(ROOT))
from native_texture_base import NativeTextureBase
from model import PixelTexture

torch.set_num_threads(4)
torch.manual_seed(42)
original = NativeTextureBase().eval()
exported = PixelTexture().eval()
exported.load_state_dict(original.state_dict(), strict=True)
inputs = torch.randint(0, 256, (2, 4, 3, 128, 128), dtype=torch.uint8)
with torch.inference_mode():
    expected = original(torch.cat((inputs, inputs), dim=2))
    actual = exported(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
print(json.dumps({'architecture_equivalence': 'PASS', 'max_absolute_error': float((actual-expected).abs().max()),
                  'parameters': sum(p.numel() for p in exported.parameters())}))
