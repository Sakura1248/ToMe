import argparse
import time
import torch
import timm
import tome
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def accuracy(output, target, topk=(1,)):
    """计算 Top-K 准确率"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate ToMe on ImageNet")
    parser.add_argument('--data-dir', type=str, required=True, help='Path to imagenet val folder (e.g., data/val)')
    parser.add_argument('--model', type=str, default='vit_base_patch16_224', help='Timm model name')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for validation')
    parser.add_argument('--r', type=int, default=0, help='Number of tokens to merge per layer (0 means baseline)')
    parser.add_argument('--image-size', type=int, default=224, help='Image resolution')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 初始化模型
    print(f"Loading model {args.model}...")
    model = timm.create_model(args.model, pretrained=True)

    # 2. 注入 ToMe
    if args.r > 0:
        print(f"Applying ToMe with r={args.r}...")
        tome.patch.timm(model)
        # 你可以根据模型层数自定义 r 的列表，这里简单设置为每层合并 r 个 token
        # 注意: timm 的 vit base 通常有 12 层
        model.r = args.r
    else:
        print("Running Baseline (No ToMe applied).")

    model = model.to(device)
    model.eval()

    # 3. 准备数据集 (标准 ImageNet 预处理)
    transform = transforms.Compose([
        transforms.Resize(int(args.image_size / 0.875), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(f"Loading dataset from {args.data_dir}...")
    dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 4. 开始评估
    top1_acc = 0.0
    top5_acc = 0.0
    total_samples = 0

    print("Starting evaluation...")
    start_time = time.time()

    with torch.no_grad():
        for i, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))

            batch_size = images.size(0)
            top1_acc += acc1.item() * batch_size
            top5_acc += acc5.item() * batch_size
            total_samples += batch_size

            if i % 10 == 0 or i == len(dataloader) - 1:
                print(f"Batch {i}/{len(dataloader)} | "
                      f"Top-1 Acc: {top1_acc / total_samples:.2f}% | "
                      f"Top-5 Acc: {top5_acc / total_samples:.2f}%")

    end_time = time.time()

    # 5. 打印最终结果
    print("\n" + "=" * 40)
    print(f"Model: {args.model} | ToMe r: {args.r}")
    print(f"Total Images: {total_samples}")
    print(f"Final Top-1 Accuracy: {top1_acc / total_samples:.2f}%")
    print(f"Final Top-5 Accuracy: {top5_acc / total_samples:.2f}%")
    print(f"Total Time: {end_time - start_time:.2f} seconds")
    print("=" * 40 + "\n")


if __name__ == '__main__':
    main()

    # baseline:python eval_tome.py --data-dir "C:\Users\随便\Desktop\ToMe-main\data\val" --model vit_base_patch16_224 --r 0
    # tome:python eval_tome.py --data-dir "C:\Users\随便\Desktop\ToMe-main\data\val" --model vit_base_patch16_224 --r 16