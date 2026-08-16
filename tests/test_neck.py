import torch

from myyolo.nn.neck import Neck


def show_tensor(name, x):
    """
    显示张量的基本信息
    """
    print(f"{name}")
    print(f"  shape : {x.shape}")
    print(f"  mean  : {x.mean().item():.6f}")
    print(f"  std   : {x.std().item():.6f}")
    print(f"  min   : {x.min().item():.6f}")
    print(f"  max   : {x.max().item():.6f}")
    print()


def test_neck():

    # ==========================================
    # 1. 创建 Neck
    # ==========================================

    model = Neck()

    print("=" * 70)
    print("Neck 网络结构")
    print("=" * 70)

    print(model)

    print()


    # ==========================================
    # 2. 模拟 Backbone 输出
    # ==========================================

    p3 = torch.randn(
        1,
        128,
        80,
        80
    )

    p4 = torch.randn(
        1,
        256,
        40,
        40
    )

    p5 = torch.randn(
        1,
        512,
        20,
        20
    )


    print("=" * 70)
    print("Backbone 输出")
    print("=" * 70)

    show_tensor("P3", p3)
    show_tensor("P4", p4)
    show_tensor("P5", p5)


    # ==========================================
    # 3. FPN：P5 -> P4
    # ==========================================

    print("=" * 70)
    print("FPN 第一阶段：P5 -> P4")
    print("=" * 70)


    x = model.reduce1(p5)

    show_tensor(
        "1. reduce1 后",
        x
    )


    x = model.upsample(x)

    show_tensor(
        "2. upsample 后",
        x
    )


    print("3. 与 P4 拼接前：")
    print("   x  :", x.shape)
    print("   p4 :", p4.shape)
    print()

    x = torch.cat(
        [x, p4],
        dim=1
    )

    show_tensor(
        "4. cat(x, p4) 后",
        x
    )


    x = model.c2f1(x)

    show_tensor(
        "5. c2f1 后",
        x
    )

    p4_fused = x


    # ==========================================
    # 4. FPN：P4 -> P3
    # ==========================================

    print("=" * 70)
    print("FPN 第二阶段：P4 -> P3")
    print("=" * 70)


    x = model.reduce2(x)

    show_tensor(
        "6. reduce2 后",
        x
    )


    x = model.upsample(x)

    show_tensor(
        "7. upsample 后",
        x
    )


    print("8. 与 P3 拼接前：")
    print("   x  :", x.shape)
    print("   p3 :", p3.shape)
    print()

    x = torch.cat(
        [x, p3],
        dim=1
    )

    show_tensor(
        "9. cat(x, p3) 后",
        x
    )


    x = model.c2f2(x)

    show_tensor(
        "10. c2f2 后",
        x
    )

    p3_fused = x


    # ==========================================
    # 5. PAN：P3 -> P4
    # ==========================================

    print("=" * 70)
    print("PAN 第一阶段：P3 -> P4")
    print("=" * 70)


    x = model.down1(p3_fused)

    show_tensor(
        "11. down1 后",
        x
    )


    print("12. 与 p4_fused 拼接前：")
    print("    x        :", x.shape)
    print("    p4_fused :", p4_fused.shape)
    print()


    x = torch.cat(
        [x, p4_fused],
        dim=1
    )

    show_tensor(
        "13. cat(x, p4_fused) 后",
        x
    )


    x = model.c2f3(x)

    show_tensor(
        "14. c2f3 后",
        x
    )

    p4_out = x


    # ==========================================
    # 6. PAN：P4 -> P5
    # ==========================================

    print("=" * 70)
    print("PAN 第二阶段：P4 -> P5")
    print("=" * 70)


    x = model.down2(p4_out)

    show_tensor(
        "15. down2 后",
        x
    )


    print("16. 与 P5 拼接前：")
    print("    x  :", x.shape)
    print("    p5 :", p5.shape)
    print()


    x = torch.cat(
        [x, p5],
        dim=1
    )

    show_tensor(
        "17. cat(x, p5) 后",
        x
    )


    x = model.c2f4(x)

    show_tensor(
        "18. c2f4 后",
        x
    )

    p5_out = x


    # ==========================================
    # 7. 最终结果
    # ==========================================

    print("=" * 70)
    print("Neck 最终输出")
    print("=" * 70)

    show_tensor(
        "P3_out",
        p3_fused
    )

    show_tensor(
        "P4_out",
        p4_out
    )

    show_tensor(
        "P5_out",
        p5_out
    )


    # ==========================================
    # 8. 自动检查
    # ==========================================

    assert p3_fused.shape == (
        1,
        128,
        80,
        80
    )

    assert p4_out.shape == (
        1,
        256,
        40,
        40
    )

    assert p5_out.shape == (
        1,
        512,
        20,
        20
    )

    print("Neck test passed!")


if __name__ == "__main__":
    test_neck()