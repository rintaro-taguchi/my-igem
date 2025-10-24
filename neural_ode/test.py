import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchdiffeq import odeint


# Neural ODE
class ODEFunc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),  # 入力: [y, t]
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        # 重み初期化（Xavier）
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t_scalar, y):
        t_tensor = torch.ones_like(y) * t_scalar  # (batch, 1)
        input = torch.cat([y, t_tensor], dim=1)   # shape: (batch, 2)
        return self.net(input)  # shape: (batch, 1)
    
t = torch.linspace(0, 5, 100)              # 時刻軸: shape (T,)
y_true = torch.exp(-t).unsqueeze(1)        # 正解系列: shape (T, 1)
y0 = torch.tensor([[1.0]])                 # 初期値 y(0)

func = ODEFunc()

with torch.no_grad():
    y_pred = odeint(func, y0, t, rtol=1e-5, atol=1e-7)

plt.plot(t, y_true, 'g-', label='True y(t) = exp(-t)')
plt.plot(t, y_pred.squeeze().numpy(), 'r--', label='Neural ODE (init)')
plt.legend()
plt.show()  # まだ学習はしていないので、形が合わない


# 訓練
optimizer = optim.Adam(func.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(500):
    optimizer.zero_grad()
    y_pred = odeint(func, y0, t)  # shape: (T, 1, 1)
    loss = loss_fn(y_pred.squeeze(), y_true.squeeze())
    loss.backward()
    optimizer.step()
    if epoch % 25 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

with torch.no_grad():
    y_pred = odeint(func, y0, t)

plt.plot(t, y_true, 'g-', label='True exp(-t)')
plt.plot(t, y_pred.squeeze().numpy(), 'r--', label='Neural ODE (trained)')
plt.legend()
plt.show()