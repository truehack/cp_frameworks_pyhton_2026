import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Настройки
MODEL_NAME = "distilbert-base-uncased"
DATASET_PATH = "dataset.csv"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Загрузка данных
df = pd.read_csv(DATASET_PATH)
df = df.dropna(subset=["Text", "Score"])

texts = df["Text"].astype(str).tolist()
scores = df["Score"].astype("float32").values

print("Количество примеров:", len(df))
print("Устройство:", DEVICE)


# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(texts,scores, test_size=0.2, random_state=42)

# Токенизация
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class TextDataset(Dataset):
    def __init__(self, texts, scores):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
        self.scores = torch.tensor(scores, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.scores[idx]
        }


train_dataset = TextDataset(X_train, y_train)
test_dataset = TextDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# Создание модели
class ScoreModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.2)
        self.regressor = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)

        return self.regressor(pooled)


model = ScoreModel().to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()


# Обучение
history = {
    "train_loss": [],
    "val_loss": []
}

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0

    for batch in train_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        predictions = model(input_ids, attention_mask)
        loss = criterion(predictions, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Валидация
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            predictions = model(input_ids, attention_mask)
            loss = criterion(predictions, labels)

            val_loss += loss.item()

    val_loss /= len(test_loader)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )


# Оценка модели
model.eval()

predictions_list = []
targets_list = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        predictions = model(input_ids, attention_mask)

        predictions_list.extend(
            predictions.cpu().numpy().flatten()
        )

        targets_list.extend(
            batch["labels"].numpy().flatten()
        )

predictions_list = np.array(predictions_list)
targets_list = np.array(targets_list)

mae = mean_absolute_error(targets_list, predictions_list)
rmse = np.sqrt(
    mean_squared_error(targets_list, predictions_list)
)

print("\nРезультаты:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")


# График обучения
plt.figure(figsize=(8, 5))

plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()

plt.savefig("training_loss.png")
plt.show()


# Сохранение модели
os.makedirs("trained_model", exist_ok=True)

torch.save(
    model.state_dict(),
    "trained_model/model_weights.pth"
)

tokenizer.save_pretrained("trained_model")

print("\nМодель сохранена в trained_model/")


# Функция предсказания
def predict_score(text):
    model.eval()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        prediction = model(**inputs)

    return prediction.item()


# Пример
example = "You are a terrible person."

print("\nПример предсказания:")
print("Text:", example)
print("Predicted Score:", predict_score(example))
