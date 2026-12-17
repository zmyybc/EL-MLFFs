import torch
from math import sqrt

def evaluate_new(loader, model, criterion, device):
    model.eval()
    rmse_list = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = model(data)
            loss = criterion(output, data.y).item()
            rmse = sqrt(loss)
            rmse_list.append(rmse)

    average_rmse = sum(rmse_list) / len(rmse_list)
    return average_rmse

def evaluate(loader, model, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = model(data)
            loss = criterion(output, data.y)
            total_loss += loss.item() * data.num_graphs

    average_loss = total_loss / len(loader.dataset)
    rmse = sqrt(average_loss)
    return rmse

def train(loader, model, criterion, optimizer, device, accumulation_steps=2):
    model.train()
    total_loss = 0

    for batch_idx, data in enumerate(loader):
        data = data.to(device)
        output = model(data)
        loss = criterion(output, data.y) / accumulation_steps
        loss.backward()
        total_loss += loss.item() * data.num_graphs * accumulation_steps

        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

    if len(loader) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

    average_loss = total_loss / len(loader.dataset)
    print(f'Epoch Finished, Average Loss: {average_loss}')
    return average_loss
