# Denoising-Diffusion-Probabilistic-Models-DDPM

### Topic: Generative Deep Learning (Diffusion Models)

### Dataset: MNIST (Handwritten Digits)
![q](output/output.png)

### Environment: PyTorch (GPU Required)

Diffusion models work by learning to reverse that process. The AI looks at the snowy screen and tries to predict what the "static" was so it can subtract it. It does this hundreds of times in a row.

- Start: Pure random noise.

- Step 1-99: The AI slowly wipes away the static, revealing faint shapes.

- End: A crisp, clear image of a number (like a "3" or a "7").

## 🚀 Project Description

This assignment implements a Denoising Diffusion Probabilistic Model (DDPM) as introduced by Ho et al. (2020). The goal is to generate high-quality samples of MNIST digits by learning the reverse diffusion process.

Key Components:

- Forward Process ($q$): A fixed Markov chain that gradually adds Gaussian noise to the data according to a variance schedule ($\beta_t$).

- Reverse Process ($p_\theta$): A learnable neural network (typically a U-Net) that learns to denoise the image by predicting the noise component $\epsilon$ at each time step $t$.

- Training: The model is trained to minimize the difference between the actual noise added and the predicted noise.

## 🛠️ Installation & Requirements

Warning: Diffusion models are computationally expensive. Training is significantly slower than GANs or VAEs. A GPU is strictly required for reasonable training times.

Dependencies:
```
Python 3.x
PyTorch
Torchvision (for downloading MNIST)
Matplotlib (for plotting the denoising steps)
```
## Installation:

```pip install torch torchvision matplotlib```


## 📂 Project Structure
```bash
├── notebooks/
│   └── MNIST_Diffusion.ipynb    # Main DDPM implementation
├── output/
│   └── equally_spaced_samples.png # Visualization of the reverse process (Noise -> Digit)
└── README.md
```

## ⚙️ Key Implementation Details

The notebook guides you through:

1. Defining the Noise Schedule: Setting up the $\beta$ (variance) values that determine how fast the image turns to noise.

2. The U-Net: Building the neural network architecture that takes an image and a time-step $t$ as input and outputs the predicted noise.

3. Sampling Loop: The critical function that starts with a tensor of random noise and iteratively applies the trained model to produce a digit.

## 📝 Usage

- Data Prep: The notebook automatically downloads the MNIST dataset.

- Train: Run the training loop. Be prepared for this to take time. The loss should decrease as the model gets better at "guessing" the noise.

- Visualize: The final cells generate the "Reverse Process" plot.

- Left: Pure Noise ($t=T$)

- Right: Clean Digit ($t=0$)

![aa](output/outp1ut.png)

The columns in between show the gradual "cleaning" of the image.
