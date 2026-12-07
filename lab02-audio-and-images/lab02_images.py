"""ELEC 3000 Lab 02, Part B. Run: python lab02_images.py

Uses the Keras loader normally. --data accepts the identical official MNIST
NPZ archive when TensorFlow is unavailable. All results go to results/images.
"""
from pathlib import Path
import argparse
import contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import convolve2d

KERNELS = {
    "Identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
    "Blur": np.ones((3, 3)) / 9,
    "Vertical edges": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
    "Horizontal edges": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    "Laplacian": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]),
}


def save_figure(fig, folder, name):
    fig.savefig(folder / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def digit_grid(images, folder, name, normalized=False):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for digit, ax in enumerate(axes.ravel()):
        ax.imshow(images[digit], cmap="gray", vmin=0,
                  vmax=1 if normalized else 255)
        ax.set_title(f"Digit {digit}")
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, folder, name)


def reconstruction_figure(image, folder, name, normalized=False):
    flat_image = image.reshape(-1)
    reconstructed = flat_image.reshape(28, 28)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].imshow(image, cmap="gray")
    axes[1].plot(flat_image, linewidth=0.8, color="black")
    axes[1].set_xlabel("Pixel index")
    axes[1].set_ylabel("Normalized intensity" if normalized else "Pixel intensity")
    axes[2].imshow(reconstructed, cmap="gray")
    for ax, title in zip(axes, ["Normalized" if normalized else "Original",
                                "Flattened vector", "Reconstructed"]):
        ax.set_title(title)
    axes[0].axis("off")
    axes[2].axis("off")
    fig.tight_layout()
    save_figure(fig, folder, name)
    return flat_image, reconstructed


def feature_maps(image):
    return [convolve2d(image, kernel, mode="same", boundary="symm")
            for kernel in KERNELS.values()]


def filter_grid(image, digit, folder):
    outputs = feature_maps(image)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, title, values in zip(axes.ravel(),
                                 [f"Original digit {digit}", *KERNELS],
                                 [image, *outputs]):
        ax.imshow(values, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, folder, f"B7_filters_digit_{digit}.png")
    print(f"Digit {digit} filter ranges:")
    for name, output in zip(KERNELS, outputs):
        print(f"  {name}: {output.min():.6f} to {output.max():.6f}")
    return outputs


def run(data, folder):
    # B1: Load MNIST. A local archive preserves the Keras sample ordering.
    if data is None:
        from tensorflow.keras.datasets import mnist
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    else:
        with np.load(data, allow_pickle=False) as archive:
            x_train, y_train = archive["x_train"], archive["y_train"]
            x_test, y_test = archive["x_test"], archive["y_test"]
    print("B1")
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Data type:", x_train.dtype)
    print("Minimum pixel value:", x_train.min())
    print("Maximum pixel value:", x_train.max())
    print("Label of the first image:", y_train[0])
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(x_train[0], cmap="gray")
    ax.set_title(f"Digit label: {y_train[0]}")
    ax.axis("off")
    save_figure(fig, folder, "B1_first_image.png")

    # B2 and B3: First matching example of each digit, then normalization.
    selected_indices = [int(np.where(y_train == digit)[0][0])
                        for digit in range(10)]
    representative_images = np.stack([x_train[i] for i in selected_indices])
    print("\nB2\nArray shape:", representative_images.shape)
    print("Selected indices for digits 0 to 9:", selected_indices)
    digit_grid(representative_images, folder, "B2_representatives.png")
    normalized_images = representative_images.astype(np.float32) / 255.0
    print("\nB3\nOriginal range:", representative_images.min(), representative_images.max())
    print("Normalized range:", normalized_images.min(), normalized_images.max())
    digit_grid(normalized_images, folder, "B3_normalized.png", True)

    # B4 and B5: Flattening and reshaping preserve the values and order.
    for number, image in [(4, x_train[0]),
                           (5, x_train[0].astype(np.float32) / 255.0)]:
        flat, reconstructed = reconstruction_figure(
            image, folder, f"B{number}_reconstruction.png", number == 5)
        print(f"\nB{number}\nOriginal shape:", image.shape)
        print("Flattened shape:", flat.shape)
        print("Reconstructed shape:", reconstructed.shape)
        print("Pixel range:", image.min(), image.max())
        print("Values preserved:", np.array_equal(image, reconstructed))
        assert np.array_equal(image, reconstructed)

    # B6: The colormap changes the display, not the stored array.
    image = x_train[0].astype(np.float32) / 255.0
    red = LinearSegmentedColormap.from_list("red", ["black", "red"])
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, cmap, title in zip(axes, ["gray", red], ["Grayscale", "Red"]):
        ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, folder, "B6_colours.png")

    # B7: Include 0 and 9 as requested by the deliverables checklist.
    print("\nB7")
    for digit in [0, 9, 5]:
        outputs = filter_grid(normalized_images[digit], digit, folder)

    # B8: Retain row, column and filter as separate dimensions.
    stacked_outputs = np.stack(outputs, axis=-1)
    print("\nB8\nStacked shape:", stacked_outputs.shape)
    x, y = np.meshgrid(np.arange(28), np.arange(28))
    levels = np.arange(5) * 7
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    for level, output in zip(levels, outputs):
        scaled = (output - output.min()) / (np.ptp(output) + 1e-8)
        ax.plot_surface(x, y, np.full_like(x, level),
                        facecolors=plt.cm.gray(scaled), shade=False, alpha=0.9)
    ax.set(xlabel="Width", ylabel="Height", zlabel="Channel",
           title="Stacked feature maps 28 x 28 x 5")
    ax.set_zticks(levels, labels=[str(i) for i in range(1, 6)])
    ax.view_init(elev=25, azim=-55)
    ax.set_box_aspect((1, 1, 1.3))
    fig.text(0.77, 0.5, "\n".join(f"{i}: {name}" for i, name
             in enumerate(KERNELS, 1)), va="center", fontsize=10)
    fig.subplots_adjust(right=0.73)
    save_figure(fig, folder, "B8_stack.png")

    # B9: Default C order interleaves five channels at each pixel.
    flattened_features = stacked_outputs.reshape(-1)
    print("\nB9\nStacked shape:", stacked_outputs.shape)
    print("Flattened shape:", flattened_features.shape)
    print("Number of values:", flattened_features.size)
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(flattened_features, color="black", linewidth=0.6)
    ax.set(xlabel="Feature index", ylabel="Feature value",
           title="Flattened feature vector for digit 5")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, folder, "B9_flattened_features.png")

    # B10: Identical processing for all ten digits.
    stacked_by_digit, flattened_by_digit = {}, {}
    print("\nB10")
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for digit, ax in enumerate(axes.ravel()):
        stacked = np.stack(feature_maps(normalized_images[digit]), axis=-1)
        flattened = stacked.reshape(-1)
        stacked_by_digit[digit] = stacked
        flattened_by_digit[digit] = flattened
        print(f"Digit {digit}: {stacked.shape} -> {flattened.shape}")
        assert flattened.size == 3920
        assert np.array_equal(flattened.reshape(28, 28, 5), stacked)
        ax.plot(flattened, color="black", linewidth=0.5)
        ax.set(title=f"Digit {digit}: 3920 values", xlabel="Feature index",
               ylabel="Feature value", ylim=(-4.1, 4.1))
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, folder, "B10_all_features.png")
    np.savez_compressed(folder / "image_arrays.npz",
                        representative_images=representative_images,
                        normalized_images=normalized_images,
                        selected_indices=selected_indices,
                        **{f"stack_{d}": a for d, a in stacked_by_digit.items()})
    print("\nAll reconstruction and feature-size checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/images"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "printed_output.txt").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log):
            run(args.data, args.output)
    print((args.output / "printed_output.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
