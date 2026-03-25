# Linear Regression 
- What is w doing?
    - It controls sensitivity.
    - If w is large → output changes rapidly.
    - If w is small → output changes slowly.
- What is b doing?
    - It shifts the line up or down.
- w controls slope
- b controls vertical shift

# Gradient Descent
- We have three ways to compute gradient:
- Batch Gradient Descent
    - Use all N samples
    - Stable but slow
- Stochastic Gradient Descent (SGD)
    - Use 1 sample at a time
    - Noisy but fast
- Mini-batch Gradient Descent
    - Use small chunk (like 32 samples)
    - Balanced
    - Used in deep learning
- In neural networks, we almost always use mini-batch.

# Backprop Pattern
- Gradient = (error coming from next layer) × (derivative of activation) × (input of this layer)
- Step 1: Take error from next layer.
- Step 2: Multiply by derivative of activation at that neuron.
- Step 3: Multiply by input that went into this layer.
- That gives gradient for weights.

# Flow Structure
- Forward pass: Compute outputs.
- Backward pass: Compute error at output -> Propagate error backward -> Compute gradients -> Update weights.
- Forward = data flows forward
- Backward = error flows backward

# Complete Backpropagation Example (Forward + Backward Pass)

## Network Architecture
1 Input → 1 Hidden Neuron (ReLU) → 1 Output Neuron  
Loss = Mean Squared Error (MSE)

---

## 1. Define Variables
Input:
x = 2  

True output:
y = 10  

Hidden layer:
z₁ = w₁x + b₁  
a₁ = ReLU(z₁)

Output layer:
z₂ = w₂a₁ + b₂  
ŷ = z₂  

Loss:
L = (y - ŷ)²

---

## 2. Initialize Parameters

w₁ = 1  
b₁ = 0  

w₂ = 2  
b₂ = 0  

Learning rate:
η = 0.01  

---

## 3. Forward Pass

### 3.1 Hidden Layer Linear
z₁ = w₁x + b₁  
= (1 × 2) + 0  
= 2  

### 3.2 Activation (ReLU)
ReLU(z₁) = max(0, z₁)  
Since z₁ = 2 > 0  

a₁ = 2  

### 3.3 Output Layer Linear
z₂ = w₂a₁ + b₂  
= (2 × 2) + 0  
= 4  

Prediction:
ŷ = 4  

### 3.4 Loss
L = (10 − 4)²  
= 6²  
= 36  

Forward pass complete.

---

## 4. Backpropagation

### 4.1 Output Layer Error Signal

L = (y − ŷ)²  

Derivative of loss w.r.t prediction:

dL/dŷ = -2(y − ŷ)  
= -2(10 − 4)  
= -12  

Output error signal:
δ₂ = -12  

---

### 4.2 Gradients for Output Layer

Gradient w.r.t w₂:

dL/dw₂ = δ₂ × a₁  
= -12 × 2  
= -24  

Gradient w.r.t b₂:

dL/db₂ = δ₂  
= -12  

---

### 4.3 Hidden Layer Error Signal

Step A: Propagate error through w₂

dL/da₁ = δ₂ × w₂  
= -12 × 2  
= -24  

Step B: Activation derivative

ReLU derivative:
If z₁ > 0 → derivative = 1  
Since z₁ = 2 > 0  

dL/dz₁ = -24 × 1  
= -24  

Hidden error signal:
δ₁ = -24  

---

### 4.4 Gradients for Hidden Layer

Gradient w.r.t w₁:

dL/dw₁ = δ₁ × x  
= -24 × 2  
= -48  

Gradient w.r.t b₁:

dL/db₁ = δ₁  
= -24  

---

## 5. Parameter Update

Using gradient descent:

Parameter_new = Parameter_old − η × Gradient  

Update w₂:

w₂ = 2 − 0.01 × (-24)  
= 2 + 0.24  
= 2.24  

Update b₂:

b₂ = 0 − 0.01 × (-12)  
= 0 + 0.12  
= 0.12  

Update w₁:

w₁ = 1 − 0.01 × (-48)  
= 1 + 0.48  
= 1.48  

Update b₁:

b₁ = 0 − 0.01 × (-24)  
= 0 + 0.24  
= 0.24  

---

# Core Backprop Pattern

At any layer:

1. Compute error signal (δ)
2. Gradient w.r.t weights = δ × input_to_that_layer
3. Gradient w.r.t bias = δ
4. Propagate error backward using weights and activation derivative

# Xavier Initialization (Glorot Initialization)

Used for tanh / sigmoid activations.

Weights sampled from:

Var(w)= 1/n(in)

or more precisely:

Var(w)= 2 / n(in) + n(out)

Where:

n_in = number of input connections
n_out = number of output connections

# He Initialization

Used for ReLU.

Because ReLU kills half activations (negatives → 0),
effective variance halves.

So we compensate.

Var(w)= 2/n(input)
This preserves forward signal strength.

# Deriving Adapative Moment Estimation (ADAM)

## 1. Basic Gradient Descent :-

- Parameter update rule: 𝜃=𝜃−𝜂∇𝐿
- Where:
- θ = parameter (like weight w)
- η = learning rate
- ∇L = gradient (slope of loss)
- Problem:
    - This uses only current gradient.
    - It forgets history.
---
## 2. Add memory (Momentum) :-
- Instead of using only current gradient , we keep running a average of past gradients
- We define a new variable "v" : Velocity 
- Velocity -> it is an exponential moving average of gradient
- vt=βvt−1+(1−β)gt
---
## 3. Problem with momentum alone
- some parameters may have : 
    - Large Gradient
    - Small Gradient
- We want adaptive learning rate per parameter that leads us to RMSprop idea
---
## 4. Adaptive Scaling - RMSprop
- We define a new variable 's' -> running average of squared descents
- st=β2st−1+(1−β2)gt2
- where :
    - s_t tracks magnitude of gradients
    - β₂ ≈ 0.999 typically
    - g_t² means element-wise square.
- What does 's' represents : It measures how long gradient have been recently
    - If gradients large → s becomes large
    - If gradients small → s stays small
- update rule becomes: 𝜃=𝜃- 𝜂(𝑔𝑡/sqrt(𝑠𝑡)+𝜖)
- Where: ε = small constant (like 1e-8) to avoid division by zero.
- Effect:
    - Large gradient history → divide by large number → smaller step
    - Small gradient history → divide by small number → larger step
- This gives adaptive learning rate
---
## 5. Adaptive Momentum Estimation (ADAM) = Momentum + RMSprop
- ADAM combines both idea , we maintain :
    1. v_t (first moment : mean of gradients) = β1vt−1+(1−β1)gt
    2. s_t (second moment : mean of squared gradients) = β2st−1+(1−β2)gt2
    - where :
        - β₁ ≈ 0.9
        - β₂ ≈ 0.999
- At early steps,v and s are biased toward zero because they start from 0. 
- So Adam corrects bias.
---
## 6. Bias Correction
- corrected velocity and squared gradients :
    - ``v^t=vt/1−βt1``
    - ``𝑠^𝑡=𝑠𝑡/1−𝛽𝑡2``
- Now final adam update :``θ=θ−η(v^t/sqrt(s^t)+ϵ )``
---
## What each variables means : 
- θ → parameter (weight or bias)
- g_t → gradient at current step
- v_t → smoothed average of gradients (direction memory)
- s_t → smoothed average of squared gradients (magnitude memory)
- β₁ → how much past direction we remember
- β₂ → how much past magnitude we remember
- ε → tiny number for stability
- η → learning rate
---
## Intuition in Plain Language
- Momentum part (v): "Where have gradients been consistently pointing?"
- Adaptive part (s): "How large have gradients been?"
- Final update: Move in smoothed direction, but scale step by inverse of gradient magnitude.
- That’s why Adam is stable.
---
# Sharp vs Flat Minima 

## Sharp Minimum

- Very narrow valley
- Small change in parameters → big increase in loss
- Sensitive to noise
- Usually poorer generalization

## Flat Minimum

- Wide valley
- Small change in parameters → loss barely changes
- Stable
- Usually better generalization

## Intuition:

- If your model works only for very specific weight values → sharp → fragile.
- If many nearby weight values also work well → flat → robust.

- SGD’s noise often pushes it toward flatter regions.
- Adam converges fast and can settle in sharper ones.
---
# Weight Decay
- We modify loss function.
- Original loss: L_data
- New loss: L_total = L_data + λ ||W||²
- Where:
    - λ = regularization strength
    - ||W||² = sum of squared weights
- What this does: It penalizes large weights.
- Large weights → very complex decision boundaries → overfitting.
- So weight decay forces weights to stay small.
- Engineering interpretation: It slightly pulls weights toward zero every step. That smooths the model.
---
# Dropout
- Instead of modifying loss,we modify architecture during training.
- Dropout randomly turns off neurons during training.
- Example: If dropout rate = 0.5. Each neuron has 50% chance of being disabled during that batch.
- Effect:
    - Prevents neurons from co-adapting
    - Forces redundancy
    - Improves generalization
- At test time: Dropout is turned OFF.
- If neurons cannot rely on specific other neurons always being active:
- They must learn more robust features.
- It behaves like:
- Training many smaller subnetworks simultaneously.
---
# Weight Decay vs Dropout
- Weight Decay:Controls magnitude of weights.
- Dropout:Controls reliance between neurons.
- Both reduce overfitting,but in different ways.
---
# Epoch
- One epoch = one full pass over the entire training dataset.
- If dataset has 10,000 samples: After the model has seen all 10,000 once → 1 epoch complete.
- An epoch is just how many times you allow the model to see the entire dataset.
- If you train for: 10 epochs → model sees dataset 10 times.
- Epoch is not tied to dataset size. It’s how many times you loop over it.
- Too few epochs → underfitting.
- Too many epochs → overfitting.
--- 
# Batch Size
- Batch size = number of samples used to compute one gradient update.
- If: Dataset size = 10,000, Batch size = 100
- Then: Number of updates per epoch = 10,000 / 100 = 100 updates.
- So: 1 epoch = 100 gradient steps.
- Small batch:
    - Noisy gradient
    - More stochastic
    - More regularization effect
    - Better generalization sometimes
    - Slower convergence per step
- Large batch:
    - Smooth gradient
    - Faster hardware utilization
    - May converge to sharp minima
    - Needs careful LR scaling
- As batch size increases, you often need to increase learning rate.
- Rule of thumb: Double batch size → roughly double learning rate.
- This is called linear scaling rule.
---
# Training Dynamics
- In deep networks: Loss surface is highly non-convex.
- There are:
    - Plateaus
    - Saddle points
    - Sharp valleys
- Learning rate determines how aggressively we move through this landscape.
- If LR too large: We bounce around.
- If LR too small: We crawl.
---
# Learning Rate Scheduling
## Step Decay :
- Reduce LR every fixed number of epochs.
- Example: Every 10 epochs → LR = LR × 0.1
- Use case: simple CNN training.
## Exponential Decay
- LR decreases smoothly every step.
- More continuous version of step decay.
## Cosine Annealing
- LR follows cosine curve from high → low.
- Used heavily in modern deep learning.
- Helps smoother convergence.
## Reduce On Plateau
- If validation loss stops improving → reduce LR.
- Very practical in real-world training.
---
# Flashcard
- Batch size ↑ → gradient smoother → need larger LR
- LR too big + large batch → sharp minima
- Small batch + small LR → slow but stable
- Training Loop Controls 3 knobs:
    - Batch size (noise level)
    - Learning rate (step size)
    - Epochs (training duration)
---
# Full Training Flow:
- Every loop does this:

- Step 1 : Prediction -> y_pred = model(x)
- Uses w and b.

- Step 2 : Error Measurement -> loss = loss_function(y_pred, y)
- Now the model sees how wrong it is.

- Step 3 — Backpropagation -> loss.backward()
- Now PyTorch calculates:
- How much w affects loss
- How much b affects loss
- Those numbers are stored in:
    - weight.grad
    - bias.grad

- Step 4 — Update Parameters -> optimizer.step()
- Which adjusts w and b to reduce the loss.

# Scalar
- A Scalar is a 0 dimensional array 
`` a = torch.tensor(5.0) ``
- Temperature = 30
---
# Vector
- A Vector is a list of number , it is a 1-dimensional tensor. 
`` [2,5,7] ``
- In ML , Vector usually represents features
`` v = torch.tensor([2.0, 5.0, 7.0]) ``
---
# Matrix
- A Matrix is a table of numbers.
`` [[1, 2],
   [3, 4]] ``
- Rows x Columns
- In ML , a Matrix usually represents dataset
`` m = torch.tensor([[1., 2.],
                  [3., 4.]]) ``
# Tensor
- A tensor is just a container for numbers arranged in dimensions.
- Scalar → 0D tensor
- Vector → 1D tensor
- Matrix → 2D tensor
- Image → 3D tensor
- Batch of images → 4D tensor

- Tensors in PyTorch have:
    1. Data
    2. Shape
    3. Device (CPU/GPU)
    4. Gradient tracking ability

# Full Neural Network Flow 

input x
   ↓
model(x)
   ↓
prediction
   ↓
loss(y_pred, y)
   ↓
backward()
   ↓
gradients
   ↓
optimizer.step()
   ↓
updated weights

---
# how does y_pred = model(x) works?
- We never defined model (def model(x)) but in python objects can behave like functions if they implement a special method called: __call__()
- __call__() is defined in torch.nn.Module class which we inherited already
## What __call__() does internally?
- model(x) -> model.__call__(x) -> model.forward(x)
## Why not just call forward(x) directly?
- Reason 1: Clean API
- Reason 2: Hooks & Magic 
    - Inside __call__, PyTorch also handles:
    - gradient tracking
    - hooks (advanced feature)
    - model mode (train/eval)
---
---
# Why do we need activation function ?
- Even if we stack multiple linear layers , our model will still be linear 
- linear -> linear -> linear ->
- so we need an activation function in between so it can handle the real word problems that are not straight but curve
- linear - activation -> linear -> activation
## ReLU
- Rectified Linear Unit
- Definition: f(x)= max(0,x)
### What ReLU actually does?
- if x > 0 → keep it
- if x ≤ 0 → make it 0
- so now model becomes y = W2 * ReLU(W1*x + b1) + b2
- ReLU decides: "Should this signal pass or die?"
- so the network learns which neurons to activate and which to shut off
### How to use ReLU in pytorch ?
#### 1st Method (Module way)
- self.relu = nn.ReLU()
- x = self.relu(x)
#### 2nd Method (Functional Way)
- import torch.nn.functional as F
- x = F.relu(x)
---
# Optimizer 
## SGD
- what SGD does is for each parameter: param = param - lr * param.grad
- SGD uses same learning rate for everything
- Problem :
    - Some parameters need small updates
    - Some need large updates
## Adam
- Core Idea of Adam = Adaptive + Momentum
- It improves SGD using:
    1. Momentum (memory of past gradients)
    2. Adaptive learning rate (per parameter)
### Step 1 : Momentum Idea
- Instead of using only current gradient: grad_t
- we use moving average of gradients : velocity = 0.9 * old_velocity + 0.1 * current_grad
- smooths updates
- reduces zig-zag movement

### Step 2 : Adaptive Learning Rate
- Adam tracks how large gradients usually are
- large → reduce step
- small → increase step
- Instead of w = w - lr * grad
- Adam does roughly w = w - (adaptive_lr) * (smoothed_grad)

### Why Adam is better than SGD?
| Feature            | SGD | Adam |
| ------------------ | --- | ---- |
| Same LR for all    | ✅   | ❌    |
| Uses momentum      | ❌   | ✅    |
| Adaptive updates   | ❌   | ✅    |
| Faster convergence | ❌   | ✅    |
- Important Practical Insight. In real ML jobs Adam is default choice
- SGD is used when: you want more control or in research

___

# How does backward() compute gradients?
- PyTorch tracks all operations during the forward pass as a computation graph. Each operation has a known derivative.
- During backward(), it starts from the loss and moves backward through the graph.
- At each step, it calculates how the output depends on the input, and multiplies these effects using the chain rule.
- This gives the gradient of the loss with respect to each parameter.


