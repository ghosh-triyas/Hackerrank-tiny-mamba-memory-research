import torch
from model.state_tracker import StateTracker

model = StateTracker().eval()
dummy = torch.randint(0, 41, (1, 10))

scripted = torch.jit.trace(model, dummy)
scripted.save("state_tracker.pt")