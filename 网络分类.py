import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, confusion_matrix
from torch.optim.lr_scheduler import StepLR
from sklearn.model_selection import train_test_split
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# 加载数据
def load_data(train_path, test_path):
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"训练数据文件 {train_path} 不存在")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"测试数据文件 {test_path} 不存在")

    df_train = pd.read_csv(train_path, sep=',', header=0)
    df_test = pd.read_csv(test_path, sep=',', header=0)

    df_train.columns = [col.replace(',', '').strip() for col in df_train.columns]
    df_test.columns = [col.replace(',', '').strip() for col in df_test.columns]

    df_test = df_test.drop('major_class', axis=1)

    return df_train, df_test

# 异常值检测和处理
def remove_outliers(data, labels):
    filtered_indices = (np.abs(stats.zscore(data)) < 3).all(axis=1)
    return data[filtered_indices], labels[filtered_indices]

# 数据预处理
def preprocess_data(X, y, test_ids, X_test):
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    numeric_transformer = Pipeline(steps=[('scaler', MinMaxScaler(feature_range=(-1, 1)))])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    X_preprocessed = preprocessor.fit_transform(X)
    X_test_preprocessed = preprocessor.transform(X_test)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X_preprocessed, X_test_preprocessed, y_encoded, test_ids, label_encoder

# 构建神经网络模型
class NeuralNetwork(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.3)
        self.fc4 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = torch.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        x = self.fc4(x)
        return x

# 定义损失函数和优化器
def define_model(input_dim, num_classes):
    model = NeuralNetwork(input_dim, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.2)
    return model, criterion, optimizer, scheduler

# 训练模型
# 训练模型
def train_model(model, criterion, optimizer, scheduler, train_loader, val_loader=None, num_epochs=100):
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    epochs_no_improve = 0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        print(f'Epoch {epoch + 1}/{num_epochs}, Training Loss: {train_loss:.4f}')

        if val_loader:
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            val_predictions = []
            val_true_labels = []
            with torch.no_grad():
                for inputs, labels in val_loader:
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    val_loss += criterion(outputs, labels).item()
                    val_predictions.extend(predicted.cpu().numpy())
                    val_true_labels.extend(labels.cpu().numpy())

            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            accuracy = 100 * correct / total
            f1 = f1_score(val_true_labels, val_predictions, average='weighted')
            print(f'Validation Loss: {val_loss:.4f}, Accuracy: {accuracy:.2f}%, F1 Score: {f1:.2f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= 5:
                    print("Early stopping!")
                    break

        scheduler.step()

    # 计算混淆矩阵
    if val_loader:
        model.eval()
        with torch.no_grad():
            val_predictions = []
            val_true_labels = []
            for inputs, labels in val_loader:
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_predictions.extend(predicted.cpu().numpy())
                val_true_labels.extend(labels.cpu().numpy())

        cm = confusion_matrix(val_true_labels, val_predictions)
        print("Confusion Matrix:")
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Labels')
        plt.ylabel('True Labels')
        plt.show()

    return train_losses, val_losses

# 执行程序
if __name__ == "__main__":
    train_path = '/\\train_modified.txt'
    test_path = '/\\test3.txt'
    df_train, df_test = load_data(train_path, test_path)

    X = df_train.drop(['id', 'label'], axis=1)
    y = df_train['label']
    test_ids = df_test['id']
    X_test = df_test.drop(['id'], axis=1)

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    X, y = remove_outliers(X, y)

    X_preprocessed, X_test_preprocessed, y_encoded, test_ids, label_encoder = preprocess_data(X, y, test_ids, X_test)

    X_train, X_val, y_train, y_val = train_test_split(X_preprocessed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

    model, criterion, optimizer, scheduler = define_model(X_train.shape[1], len(label_encoder.classes_))

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    train_losses, val_losses = train_model(model, criterion, optimizer, scheduler, train_loader, val_loader, num_epochs=100)

    # 绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    if val_losses:
        plt.plot(val_losses, label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

    # 预测测试集标签
    model.eval()
    with torch.no_grad():
        outputs = model(torch.tensor(X_test_preprocessed, dtype=torch.float32))
        _, pred_indices = torch.max(outputs, 1)
        pred_labels = pred_indices.cpu().numpy()
    # 保存预测结果
    results = pd.DataFrame({
        'id': test_ids,
        'result': label_encoder.inverse_transform(pred_labels)  # 转换回原始标签
    })
    file_path = '/\\exam\\2202205056.txt'
    try:
        results.to_csv(file_path, index=False, header=True)
        print(f"预测结果已保存为 {file_path}")
    except Exception as e:
        print(f"保存预测结果失败: {e}")