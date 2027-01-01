# Como executar

O Kivy 2.3.2 suporta Python 3.8 a 3.14. Usa Python 3.14; Python 3.15 não é suportado.

Instala as dependências necessárias para o servidor e a aplicação:

```powershell
py -3.14 -m pip install Flask joblib numpy scikit-learn opencv-python mediapipe kivy
```

Abre dois terminais na pasta do projeto.

**Terminal 1 — iniciar o servidor:**

```powershell
py -3.14 api.py
```

**Terminal 2 — abrir a aplicação:**

```powershell
py -3.14 app.py
```