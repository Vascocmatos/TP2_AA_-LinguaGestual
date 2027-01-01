# Como executar

Usa Python 3.14 (Python 3.15 não é suportado). Na raiz do projeto, cria o
ambiente virtual se ainda não existir:

```powershell
py -3.14 -m venv .venv
```

Instala as dependências usando diretamente o Python do ambiente virtual:

```powershell
.\.venv\Scripts\python.exe -m pip install Flask joblib numpy scikit-learn opencv-python mediapipe kivy
```

Abre dois terminais na pasta do projeto. Os comandos seguintes também usam
diretamente o Python da `.venv`, para garantir que usam as dependências
instaladas acima.

**Terminal 1 — iniciar a API:**

```powershell
.\.venv\Scripts\python.exe api.py
```

A API usa o ficheiro `modelo_svm_rbf.pkl` na raiz do projeto e fica disponível
apenas neste computador, em `http://127.0.0.1:5000`. Opcionalmente, confirma que
está pronta no segundo terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
```

**Terminal 2 — abrir a aplicação:**

```powershell
.\.venv\Scripts\python.exe app.py
```

A aplicação precisa de uma câmara acessível (índice 0). Na primeira execução,
descarrega automaticamente o modelo do MediaPipe para
`scripts_auxiliares/hand_landmarker.task`, por isso precisa de acesso à internet
e permissão para escrever nessa pasta.
