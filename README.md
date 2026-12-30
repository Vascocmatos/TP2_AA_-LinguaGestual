# API de classificação de língua gestual

Esta API Flask recebe landmarks de uma mão em JSON e devolve a letra prevista pelo modelo SVM RBF treinado na Fase 2.

A API não recebe imagens nem acede à câmara. O cliente é responsável por extrair os landmarks; a API valida os dados, aplica a normalização utilizada no treino e executa a previsão.

## Ficheiros utilizados

- `api.py`: aplicação Flask e endpoint de previsão.
- `modelo_svm_rbf.pkl`: modelo treinado, carregado quando a API inicia.
- `hand_landmark_extractor.py`: extrator usado pelo cliente para obter landmarks a partir de uma imagem.

O ficheiro `modelo_svm_rbf.pkl` tem de estar na mesma pasta que `api.py`. A API termina com erro explícito se o ficheiro não existir, não puder ser carregado ou não tiver sido treinado com `probability=True`.

## Instalação

Instala as dependências da API no ambiente Python do projeto:

```powershell
python -m pip install Flask joblib numpy scikit-learn
```

## Executar

Na pasta do projeto, inicia o servidor com:

```powershell
python api.py
```

Por omissão, o servidor fica disponível localmente em `http://127.0.0.1:5000`.

## Verificar se a API está ativa

Envia um pedido `GET` para:

```text
http://127.0.0.1:5000/health
```

Resposta esperada:

```json
{
  "status": "ok"
}
```

## Classificar um gesto

Envia um pedido `POST` para `http://127.0.0.1:5000/predict` com o cabeçalho `Content-Type: application/json`.

O corpo tem de conter:

- `hand`: `"Left"` ou `"Right"`, conforme o valor devolvido pelo extrator;
- `landmarks`: uma lista com exatamente 21 pontos, cada um com três coordenadas numéricas `[x, y, z]`.

Exemplo de estrutura com valores ilustrativos. No uso real, envia os valores devolvidos pelo extrator:

```json
{
  "hand": "Right",
  "landmarks": [
    [0, 0, 0],
    [12, -6, -2],
    [18, -12, -4],
    [24, -18, -6],
    [30, -24, -8],
    [10, 8, -2],
    [12, 16, -4],
    [14, 22, -6],
    [16, 28, -8],
    [4, 10, -2],
    [4, 20, -4],
    [4, 30, -6],
    [4, 40, -8],
    [-4, 10, -2],
    [-6, 20, -4],
    [-8, 30, -6],
    [-10, 40, -8],
    [-10, 8, -2],
    [-14, 16, -4],
    [-18, 24, -6],
    [-22, 32, -8]
  ]
}
```

Para criar o conteúdo a partir do resultado do `HandLandmarkExtractor`, converte o array NumPy para uma lista Python:

```python
payload = {
    "hand": maos[0]["hand"],
    "landmarks": maos[0]["landmarks"].tolist()
}
```

As coordenadas enviadas devem ser as coordenadas devolvidas pelo extrator. A API desloca os pontos para que o pulso fique na origem, reflete a coordenada horizontal para mãos esquerdas e normaliza a escala antes de classificar.

Resposta de previsão:

```json
{
  "letter": "A",
  "confidence": 0.95
}
```

O valor de `confidence` é a probabilidade estimada pelo SVM para a letra prevista, entre `0` e `1`. É uma estimativa do modelo, não uma garantia de que a previsão esteja correta. A API exige um modelo SVM treinado com `probability=True`.

## Validação e erros

Pedidos inválidos recebem HTTP `400` com um objeto JSON que contém `error`. A API valida o JSON, o identificador da mão, a forma dos landmarks, os valores numéricos e a escala dos pontos.

Erros inesperados durante o processamento são devolvidos como HTTP `500` com uma mensagem genérica em JSON. Os detalhes técnicos não são enviados ao cliente.

## Fluxo entre cliente e API

1. O cliente captura uma imagem e usa `HandLandmarkExtractor` para detetar a mão.
2. O cliente envia a mão e os 21 landmarks para `POST /predict`.
3. A API pré-processa os pontos, chama o modelo carregado e devolve a letra prevista.
4. O cliente apresenta a resposta ao utilizador.

O cliente não deve normalizar os landmarks antes de os enviar, porque essa normalização já é feita pela API.
