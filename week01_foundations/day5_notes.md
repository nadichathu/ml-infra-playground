# Day 5 — Optimization (SGD vs Adam)

## Gradient Descent (core idea)
Update rule:
\[
w_{\text{new}} = w_{\text{old}} - \eta \cdot \nabla f(w_{\text{old}})
\]
![alt text](image-2.png)

- **w** = model parameters (weights).  
- **∇f(w)** = gradient of the loss (slope).  
- **η (learning rate)** = step size.  

Goal: keep updating weights until loss is minimized.

---

## Optimizers you tested

### SGD (with momentum)
- Uses **mini-batch gradients** (fast but noisy).  
- Momentum smooths the path by averaging recent gradients.  
- Needs tuning of learning rate.  
![alt text](image-3.png)

### Adam
- Adapts learning rate **per parameter** using gradient mean & variance.  
- Often converges faster at the start.  
- Good default, less sensitive to initial learning rate.  
![alt text](image-4.png)

---

## Experiment Setup
- Dataset: **MNIST subset**  
- Model: **Simple MLP** (2 linear layers + ReLU).  
- Batch size: 128  
- Epochs: 2  
- Device: CPU  

---

## Results

| Optimizer | Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-----------|-------|------------|-----------|----------|---------|
| SGD       | 1     | 0.678      | 0.807     | 0.511    | 0.850   |
| SGD       | 2     | 0.273      | 0.919     | 0.276    | 0.916   |
| Adam      | 1     | 0.824      | 0.780     | 0.484    | 0.858   |
| Adam      | 2     | 0.335      | 0.904     | 0.394    | 0.882   |

- **Best SGD acc:** 0.916  
- **Best Adam acc:** 0.882  

---

## Observations
- SGD started slightly stronger and ended with **better validation accuracy**.  
- Adam converged quickly but plateaued lower than SGD.  
- With longer training or tuned hyperparams, results could flip.  

---

## Takeaways
- **SGD + momentum** can outperform Adam if learning rate is tuned.  
- **Adam** is easier to use out-of-the-box, but may not always generalize best.  
- Always compare both (and maybe try schedulers).  

---

## Next Steps
- Try training for 5–10 epochs and recompare.  
- Experiment with different learning rates (SGD: 0.01–0.1, Adam: 1e-3–1e-4).  
- Add a **learning rate scheduler** (e.g. StepLR, CosineAnnealing) to see if accuracy improves.
