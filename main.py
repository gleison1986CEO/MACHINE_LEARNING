# Passo 1: Importando bibliotecas
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Carregar o conjunto de dados Iris
iris = load_iris()
X = iris.data  # características (sépalas e pétalas)
y = iris.target  # rótulos (espécies)

# Passo 2: Pré-processamento dos Dados
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Passo 3: Construir o Modelo
model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=(4,)),  # camada de entrada
    tf.keras.layers.Dense(10, activation='relu'),                    # camada oculta
    tf.keras.layers.Dense(3, activation='softmax')                   # camada de saída (3 classes)
])

# Compilar o modelo
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Passo 4: Treinar o Modelo
model.fit(X_train, y_train, epochs=50, batch_size=5, verbose=1)

# Passo 5: Avaliar o Modelo
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f'\n✅ Acurácia no teste: {accuracy:.2f}')

# Passo 6: Fazer Previsões
# Exemplo: prever a classe de uma nova flor
nova_flor = np.array([[5.1, 3.5, 1.4, 0.2]])  # semelhante a uma Iris Setosa
nova_flor = scaler.transform(nova_flor)  # normalizar
predicao = model.predict(nova_flor)
classe_prevista = iris.target_names[np.argmax(predicao)]
print(f'🔍 A flor prevista é da espécie: {classe_prevista}')
