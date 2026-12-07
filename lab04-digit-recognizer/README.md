# Lab 4: Handwritten digit recogniser

A small neural network learns to read handwritten digits (0 to 9).

1. Train it on the MNIST dataset (60,000 example digits).
2. Test it on 10,000 digits it hasn't seen. It gets about **95%** right.
3. Test it again on digits written by students in our class, and look at which digits it gets wrong most.

## Files

| File | What it is |
|---|---|
| `Lab4.ipynb` | The full notebook: train, test, charts |
| `mnist_digits.keras` | The trained model, ready to load |
| `results/class_predictions.csv` | The model's guess for every class digit |
| `results/class_errors.csv` | Only the digits it got wrong |
| `Lab04_Report_Team27.pdf` | Our team report |

## Run it

Easiest: open [Google Colab](https://colab.research.google.com/), choose **File > Upload notebook**, pick `Lab4.ipynb`, then **Runtime > Run all**.

The class handwriting images are not included. The notebook asks you to upload a zip of digit images. Skip that part, or use your own photos of digits.

To use the trained model in your own code:

```python
import tensorflow as tf
model = tf.keras.models.load_model("mnist_digits.keras")
```
