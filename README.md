# Physical AI — Яндекс Практикум (Практики 1–4)

Репозиторий содержит код, отчёты, предзарегистрированные гипотезы/ожидания, видео-артефакты и сырые логи обучения/оценки по всем четырём практическим работам курса **«Физический ИИ»**.

## Сводка результатов

| Практика | Тема | Ключевые результаты | Отчёт | Код и артефакты |
| --- | --- | --- | --- | --- |
| **Практика 1** | Симуляция MuJoCo / MJX, обучение PPO (`my_first_run`) и анализ обобщения | 1001 итерация (`mean_reward = 1396.64 ≥ 1100`); In-domain SR `10/10`, Far cube SR `5/10`, Obs noise `0.02` SR `4/10` | [practice1_report.md](reports/practice1_report.md) | Корень репо, [artifacts/practice1/](artifacts/practice1/) (6 видео + VNC-скриншот) |
| **Практика 2** | Настройка обучения RL, reward shaping и эксперимент по предзарегистрированной гипотезе | 5 прогонов (`baseline`, `max_iters_500`, `box_target_strong`, `qpos_strong`, `no_floor_collision_x10`) + 10-эпизодные rollout-оценки и видео | [practice2_report.md](reports/practice2_report.md) · [гипотеза](reports/practice2_hypothesis.md) | Корень репо, [artifacts/practice2/](artifacts/practice2/) (5 eval-видео) |
| **Практика 3** | Визуальный Behavioral Cloning (ResNet-18) и LeRobotDataset v3.0 | 10/10 unit-тестов; `bc_1k`: `33/50 (66.0%)`, `bc_10k`: `44/50 (88.0%)`, RL expert: `48/50 (96.0%)` | [practice3_report.md](reports/practice3_report.md) | [practice3/](practice3/), [artifacts/practice3/](artifacts/practice3/) |
| **Практика 4** | Мультимодальный BC (Камера + Проприоцепция) и Ablation Study | `bc_image`: `44/50 (88%)`, `bc_proprio`: `0/50 (0%)`, `bc_both_mlp`: `44/50 (88%, eval_loss −42.6%, шаги −27%)`, `bc_both_identity`: **`46/50 (92%)`** | [practice4_report.md](reports/practice4_report.md) · [ожидания](reports/practice4_expectations.md) | [practice4/](practice4/), [artifacts/practice4/](artifacts/practice4/) (логи обучения и оценки) |

## Структура репозитория

```text
.
├── README.md
├── config.py, train.py, inference.py, ...   # Код Практик 1–2 (MJX / PPO)
├── environment/, scripts/, tests/           # Окружение и тесты Практик 1–2
├── practice3/                               # Код Практики 3 (LeRobot + Image BC)
├── practice4/                               # Код Практики 4 (Multimodal BC + Ablation + тесты)
├── reports/
│   ├── practice1_report.md
│   ├── practice2_hypothesis.md
│   ├── practice2_report.md
│   ├── practice3_report.md
│   ├── practice4_expectations.md
│   └── practice4_report.md
└── artifacts/
    ├── practice1/                           # VNC-скриншот + 6 видео (checkpoint & OOD eval)
    ├── practice2/                           # 5 rollout-видео по всем конфигурациям
    ├── practice3/                           # Визуализация эпизода (episode_visualization.png)
    └── practice4/                           # Сырые логи обучения (100 эпох) и 50-эпизодных eval
```

## Оборудование и окружение
Все эксперименты выполнены в официальных GPU Docker-контейнерах курса (`environment/Dockerfile`) на **NVIDIA GeForce RTX 3060 (12 GB VRAM)**.
