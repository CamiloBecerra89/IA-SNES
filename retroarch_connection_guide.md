# 🎮 Conectar la IA a RetroArch (Guía Avanzada)

Esta guía explica cómo conectar los modelos entrenados a **RetroArch** directamente, en lugar de usar `gym-retro`. Esto te permite:

- Usar tu emulador RetroArch configurado (con shaders, filtros, etc.)
- Controlar el juego desde el modelo de IA mientras ves el gameplay
- Grabar con herramientas de RetroArch
- Mayor flexibilidad en la configuración del emulador

---

## 📋 Requisitos

1. **RetroArch** instalado (versión 1.9.0+)
2. **Network Command Interface** habilitado en RetroArch
3. Python con las dependencias del proyecto

---

## 🔧 Paso 1: Configurar RetroArch

### Habilitar Network Command Interface

1. Abre RetroArch
2. Ve a `Settings` → `Network`
3. Activa `Network Commands` (ON)
4. Configura `Network Command Port` (default: `55355`)
5. Guarda la configuración

### Verificar la conexión

Desde la terminal:

```bash
# Probar conexión (envía comando VERSION)
echo "VERSION" | nc -u -w1 localhost 55355
```

Si funciona, deberías ver la versión de RetroArch.

---

## 🎯 Paso 2: Script de conexión

He aquí un script básico que conecta tu modelo a RetroArch:

```python
# retroarch_play.py
import socket
import time
import numpy as np
import torch
from play import ActorCritic, _preprocess
from collections import deque

class RetroArchConnector:
    """Conector a RetroArch mediante Network Commands."""
    
    def __init__(self, host='127.0.0.1', port=55355):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(f"🔗 Conectado a RetroArch en {host}:{port}")
    
    def send_command(self, cmd):
        """Envía un comando a RetroArch."""
        self.sock.sendto(cmd.encode(), (self.host, self.port))
    
    def press_button(self, button):
        """Presiona un botón SNES."""
        # Mapeo de botones RetroArch
        # B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R
        buttons_map = {
            'B': 'INPUT_STATE 0 0 0',
            'Y': 'INPUT_STATE 0 0 1',
            'A': 'INPUT_STATE 0 0 8',
            'X': 'INPUT_STATE 0 0 9',
            'L': 'INPUT_STATE 0 0 10',
            'R': 'INPUT_STATE 0 0 11',
            'UP': 'INPUT_STATE 0 0 4',
            'DOWN': 'INPUT_STATE 0 0 5',
            'LEFT': 'INPUT_STATE 0 0 6',
            'RIGHT': 'INPUT_STATE 0 0 7',
        }
        if button in buttons_map:
            self.send_command(buttons_map[button])
    
    def reset(self):
        """Reinicia el juego."""
        self.send_command('RESET')
    
    def pause(self):
        """Pausa el emulador."""
        self.send_command('PAUSE_TOGGLE')
    
    def screenshot(self):
        """Toma captura de pantalla."""
        self.send_command('SCREENSHOT')
    
    def close(self):
        self.sock.close()
```

---

## 🚀 Paso 3: Uso práctico

### Opción A: Control manual con IA

```bash
# 1. Inicia RetroArch y carga tu ROM de SNES
# 2. Asegúrate de que Network Commands esté habilitado
# 3. Ejecuta el script de control:

python3 retroarch_play.py --model model_dkc2.pt
```

### Opción B: Leer frames desde RetroArch

Para una integración completa, necesitas leer los frames del emulador. Opciones:

#### **Opción B.1: Usar capturas de pantalla**

```python
import mss
import numpy as np
from PIL import Image

def capture_retroarch_window():
    """Captura la ventana de RetroArch."""
    with mss.mss() as sct:
        # Encuentra la ventana de RetroArch (ajusta coordenadas)
        monitor = {"top": 100, "left": 100, "width": 512, "height": 448}
        img = np.array(sct.grab(monitor))
        return img[:, :, :3]  # RGB
```

#### **Opción B.2: Usar RAM Watch de RetroArch**

RetroArch puede exponer la memoria del juego mediante:
- **RetroArch Cheats/Watch Memory**
- Lua scripting (en algunos cores)

---

## 🎥 Paso 4: Script completo de ejemplo

```bash
# Archivo: retroarch_ai_controller.py
```

```python
#!/usr/bin/env python3
import socket
import time
import numpy as np
import torch
from play import ActorCritic, GAMES, N_ACTIONS, FRAME_STACK
import mss
from collections import deque

class RetroArchAI:
    def __init__(self, model_path, game_key, host='127.0.0.1', port=55355):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = (host, port)
        
        # Cargar modelo
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = ActorCritic(N_ACTIONS).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        self.device = device
        
        self.frames = deque(maxlen=FRAME_STACK)
        print(f"✅ Modelo cargado. Conectado a RetroArch en {host}:{port}")
    
    def send_input(self, action):
        """Convierte acción lógica (0-11) a comandos RetroArch."""
        # Resetear todos los botones
        self.sock.sendto(b"INPUT_STATE 0 0 RESET", self.addr)
        
        # Mapeo de acciones a botones
        if action == 1:  # LEFT
            self.sock.sendto(b"INPUT_STATE 0 0 6 1", self.addr)
        elif action == 2:  # RIGHT
            self.sock.sendto(b"INPUT_STATE 0 0 7 1", self.addr)
        elif action == 3:  # UP
            self.sock.sendto(b"INPUT_STATE 0 0 4 1", self.addr)
        elif action == 4:  # DOWN
            self.sock.sendto(b"INPUT_STATE 0 0 5 1", self.addr)
        elif action == 5:  # A (Jump)
            self.sock.sendto(b"INPUT_STATE 0 0 8 1", self.addr)
        elif action == 6:  # B (Action)
            self.sock.sendto(b"INPUT_STATE 0 0 0 1", self.addr)
        elif action == 7:  # X (Shoot)
            self.sock.sendto(b"INPUT_STATE 0 0 9 1", self.addr)
        elif action == 8:  # Y+RIGHT (Dash)
            self.sock.sendto(b"INPUT_STATE 0 0 1 1", self.addr)
            self.sock.sendto(b"INPUT_STATE 0 0 7 1", self.addr)
        elif action == 9:  # L
            self.sock.sendto(b"INPUT_STATE 0 0 10 1", self.addr)
        elif action == 10:  # R
            self.sock.sendto(b"INPUT_STATE 0 0 11 1", self.addr)
        elif action == 11:  # SPECIAL (X+A)
            self.sock.sendto(b"INPUT_STATE 0 0 9 1", self.addr)
            self.sock.sendto(b"INPUT_STATE 0 0 8 1", self.addr)
    
    def capture_frame(self):
        """Captura frame de la ventana de RetroArch (ajusta coordenadas)."""
        with mss.mss() as sct:
            # AJUSTAR estas coordenadas a tu ventana de RetroArch
            monitor = {"top": 50, "left": 50, "width": 512, "height": 448}
            img = np.array(sct.grab(monitor))
            return img[:, :, :3]
    
    def run(self, fps=60):
        """Ejecuta el modelo frame a frame."""
        frame_time = 1.0 / fps
        
        print("🎮 Iniciando control de IA. Presiona Ctrl+C para detener.")
        print("   Asegúrate de que RetroArch esté ejecutando el juego.")
        
        try:
            while True:
                t_start = time.time()
                
                # Capturar y preprocesar frame
                frame = self.capture_frame()
                # TODO: preprocesar a 84x84 grayscale y hacer stack
                
                # Por ahora, envía acción aleatoria como demo
                # (reemplazar con inferencia del modelo real)
                action = np.random.randint(0, N_ACTIONS)
                
                self.send_input(action)
                
                elapsed = time.time() - t_start
                if elapsed < frame_time:
                    time.sleep(frame_time - elapsed)
                    
        except KeyboardInterrupt:
            print("\n⏹ Detenido por el usuario")
        finally:
            self.sock.close()

if __name__ == "__main__":
    ai = RetroArchAI("model_dkc2.pt", "dkc2")
    ai.run()
```

---

## ⚠️ Limitaciones actuales

1. **Network Command Interface de RetroArch es limitado:**
   - No permite leer frames directamente
   - No expone RAM del juego
   - Solo envía comandos de input

2. **Soluciones:**
   - Usar captura de pantalla (añade latencia)
   - Usar Lua scripting en cores compatibles
   - Usar **BizHawk** en lugar de RetroArch (mejor API de scripting)

---

## 🔥 Alternativa recomendada: BizHawk

**BizHawk** es un emulador multi-sistema con excelente soporte de Lua scripting:

```lua
-- Script Lua para BizHawk
while true do
    -- Leer RAM
    local x_pos = memory.readbyte(0x0711)
    local lives = memory.readbyte(0x0605)
    
    -- Capturar frame
    local frame = client.screenshot()
    
    -- Enviar a Python mediante socket
    -- (implementar comunicación Python ↔ Lua)
    
    emu.frameadvance()
end
```

---

## 📚 Recursos adicionales

- [RetroArch Network Commands](https://docs.libretro.com/development/retroarch/network-control-interface/)
- [BizHawk Lua API](http://tasvideos.org/Bizhawk/LuaFunctions.html)
- [PCSX2 Python API](https://github.com/GovanifY/pypcsx2) (para juegos de PSX/PS2)

---

## ✅ Recomendación final

**Para la mayoría de usuarios:**
- Usa el script `play.py` con `gym-retro` (más simple, ya funciona)

**Para usuarios avanzados que quieren RetroArch:**
- Usa captura de pantalla + Network Commands (latencia ~16ms)
- O migra a BizHawk para control total

**Para desarrollo serio:**
- `gym-retro` es la mejor opción (diseñado para RL)
- RetroArch es mejor para jugar manualmente con filtros/shaders
