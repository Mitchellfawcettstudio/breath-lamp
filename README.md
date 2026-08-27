# Breath — AI-Native Stress-Sensing Desk Lamp

A desk lamp that reads your breathing rate contactlessly through 60GHz mmWave radar, detects sustained stress using an on-device trained machine learning model, and guides your nervous system back to calm through an asymmetric breath-pacing light sequence.

## How it works

1. **Perceive** — MR60BHA2 60GHz mmWave radar reads breathing rate contactlessly, no camera, no wearable
2. **Record** — 30-second personal baseline calibration captures your calm breathing rhythm on first use
3. **Decide** — Edge Impulse trained classifier (calm/stressed, 2-class, int8 quantized) runs inference every 5 seconds on-device. Requires 3 consecutive stressed windows (15 seconds sustained) before triggering — designed to avoid false positives during normal work
4. **Act** — asymmetric breath-pacer sequence activates: 4.5s inhale / 0.5s hold / 5.5s exhale / 0.5s hold, smoothstep-curved, gamma-corrected, blue shifting to green. Light leads breathing down rather than imposing a fixed rhythm
5. **Settle** — once breathing returns to calm, lamp settles back to idle work light

## Two modes

- **WORK** — steady warm off-white light, radar watching continuously
- **RELAX** — slow ambient red→purple→pink colour journey, radar watching continuously

Both modes run the same AI agent underneath. Neither is agent-dead.

## Hardware

- Seeed Studio MR60BHA2-XIAO (XIAO ESP32C6 + 60GHz mmWave radar, integrated)
- WS2812B 12-LED addressable ring
- 0.91" SSD1306 OLED display (I2C)
- Two momentary push buttons
- Frosted glass diffuser dome

## AI model

Trained in Edge Impulse on 10 x 60-second labelled breathing sessions (5 calm, 5 stressed). Flatten processing block, 5-second windows at 10Hz, quantized int8, EON compiler. Runs entirely on-device — no cloud, no WiFi, fully air-gapped.

## Screen states

`WORK` / `RELAX` / `RECORD` / `BREATHE` / `SETTLED`

## Built by

Mitchell Fawcett — Mitchell Fawcett Studios, Devon, UK
Submitted to GOSIM Spotlight Shenzhen 2026
