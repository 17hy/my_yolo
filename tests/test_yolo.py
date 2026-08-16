import torch

from myyolo.models import YOLO


def show_tensor(name, x):
    print(f"{name}")
    print(f"  shape : {x.shape}")
    print(f"  mean  : {x.mean().item():.6f}")
    print(f"  std   : {x.std().item():.6f}")
    print(f"  min   : {x.min().item():.6f}")
    print(f"  max   : {x.max().item():.6f}")
    print()


def test_yolo():
    model = YOLO()
    model.eval()

    x = torch.randn(1, 3, 640, 640)

    with torch.no_grad():
        outputs = model(x)

    print("=" * 70)
    print("YOLO 输出")
    print("=" * 70)

    assert isinstance(outputs, list)
    assert len(outputs) == 3

    show_tensor("Output 0", outputs[0])
    show_tensor("Output 1", outputs[1])
    show_tensor("Output 2", outputs[2])

    assert outputs[0].shape == (1, 84, 80, 80)
    assert outputs[1].shape == (1, 84, 40, 40)
    assert outputs[2].shape == (1, 84, 20, 20)

    print("YOLO test passed!")


if __name__ == "__main__":
    test_yolo()
