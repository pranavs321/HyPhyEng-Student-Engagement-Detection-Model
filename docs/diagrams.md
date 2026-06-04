DO# Block Diagrams for HyPhyEng Paper

The user requested diagrams to be drawn in Lucidchart/draw.io. To help you build them, here are the equivalent Mermaid.js representations. You can copy-paste these into any Markdown editor that supports Mermaid, or use the live editor at [mermaid.live](https://mermaid.live/) to generate PNG/PDF exports for your LaTeX document.

## Figure 1: Main 6-Layer Architecture

```mermaid
graph LR
    subgraph L1 [LAYER 1: Data Ingestion]
        D1[DAiSEE Videos]
        D2[Binary Labels 0,1]
        D3[1,723 test videos]
    end

    subgraph L2 [LAYER 2: Preprocessing]
        P1[MediaPipe Face Mesh 478]
        P2[EAR + MAR Computation]
        P3[Head Pose pitch, yaw, roll]
        P4[Iris Gaze Estimation]
        P5[rPPG CHROM BVP Signal]
        P6[Optical Flow Farneback]
    end
    
    L1 --> L2

    subgraph L3 [LAYER 3: Feature Engineering]
        F1[Rolling Stats mean,std,deriv]
        F2[FFT Spectral top-5 coeffs]
        F3[Blink Rate, Gaze Aversion, Face Detection]
        Out3[Output: 30, 58 tensor per video]
    end
    
    L2 -- "Output: (30, 12) tensor per video" --> L3

    subgraph L4 [LAYER 4: Deep Learning]
        M1[EfficientNetB0 frozen]
        M2[BiLSTM 256x2]
        M3[Temporal Attention]
        M4[Fusion MLP 512+58 -> 1]
        M1 --> M2
        M2 --> M3
        M3 --> M4
    end

    L3 -- "Feature Fusion Input" --> M4
    L3 --> L4

    subgraph L5 [LAYER 5: Evaluation]
        E1[Threshold: 0.40]
        E2[PERCLOS Override]
        E3[Confusion Mat, ROC/PR Curves, t-SNE]
    end

    L4 --> L5

    subgraph L6 [LAYER 6: Dashboard]
        Dsh1[Flask App]
        Dsh2[Instructor Feedback]
    end

    L5 --> L6
```

## Figure 2: Deep Model Architecture Detail

```mermaid
graph TD
    Inp[Input: T=30 frames 224x224x3] --> EN[EfficientNetB0 ImageNet, FROZEN]
    EN --> |"Input: (Bx30, 3, 224, 224)<br>Output: (Bx30, 1280)<br>Reshape -> (B, 30, 1280)<br>Params: 5.3M frozen"| BL[BiLSTM 2 layers, 256 hidden]
    BL --> |"Input: (B, 30, 1280)<br>Output: (B, 30, 512)<br>Dropout: 0.3<br>Params: 6.3M trainable"| TA[Temporal Attention Pooling]
    TA --> |"Linear(512->256) -> Tanh<br>Linear(256->1) -> Softmax over T<br>Weighted sum -> (B, 512)<br>Params: 131K trainable"| context[context B, 512]
    
    EngFeat[Engineered Features B, 58<br>mean-pooled over T] --> Concat
    context --> Concat[Concat -> B, 570]
    
    Concat --> MLP["Linear(570, 256) -> BN -> ReLU -> Drop<br>Linear(256, 64) -> BN -> ReLU -> Drop<br>Linear(64, 1) -> Sigmoid"]
    
    MLP --> Out["Output: p(Engaged) in [0, 1]<br>Params: 163K trainable"]
    
    style Inp fill:#f9f,stroke:#333,stroke-width:2px
    style Out fill:#bbf,stroke:#333,stroke-width:2px
```

## Figure 3: PERCLOS Override Decision Flowchart

```mermaid
graph TD
    Start[Model outputs prob p] --> Q1{"Is p > 0.55?<br>(Confident Engaged)"}
    
    Q1 -- YES --> KeepE[KEEP prediction: Engaged<br>No override applied]
    Q1 -- NO --> Q2{"Is p < 0.40?<br>(Confident Disengaged)"}
    
    Q2 -- YES --> KeepD[KEEP prediction: Disengaged<br>No override needed]
    Q2 -- NO --> HardCheck{"HARD OVERRIDE CHECK:<br>PERCLOS > 40%?<br>Micro-sleep > 10 frames?<br>Face absent > 60%?"}
    
    HardCheck -- YES --> ForceD[Force p = 0.10: Disengaged]
    HardCheck -- NO --> SoftCheck["SOFT BOOST CHECK:<br>Count active signals:<br>- Low EAR <0.30<br>- High gaze >0.22<br>- High pitch >0.30<br>- High yaw >0.025<br>- Low flow <0.18<br>- Yawn MAR>0.60<br>- High blinks >10"]
    
    SoftCheck --> Count{"Count signals"}
    
    Count -- ">=4 signals" --> Boost70[70% boost]
    Count -- "3 signals" --> Boost50[50% boost]
    Count -- "2 signals" --> Boost25[25% boost]
    Count -- "<2 signals" --> Boost0[no boost]
    
    Boost70 --> Apply[Apply proximity scaling<br>p_final = p - boost<br>Clamp to 0.05, 1.0]
    Boost50 --> Apply
    Boost25 --> Apply
    Boost0 --> Apply
```

## Figure 4: Feature Engineering Pipeline (Layer 2 -> Layer 3)

```mermaid
graph LR
    Raw["RAW VIDEO<br>(30 sampled frames, 224x224)"] --> MP[MediaPipe FaceMesh 478 landmarks]
    Raw --> rPPG[rPPG CHROM Pipeline]
    Raw --> Flow[Optical Flow Farneback Dense]
    Raw --> FrameNorm["frame_idx_norm (0.0 -> 1.0)"]
    
    MP --> |"EAR_L, EAR_R<br>MAR<br>Head Pitch, Yaw, Roll<br>Gaze Yaw, Gaze Pitch<br>face_detected"| L2Out["Result: (30, 12) raw features per video"]
    
    rPPG --> |"Forehead ROI extraction<br>RGB normalization<br>Xs, Ys, alpha, BVP<br>Band-pass FFT -> Z-score"| L2Out
    
    Flow --> |"Mean magnitude per frame"| L2Out
    FrameNorm --> L2Out
    
    L2Out --> FE["FEATURE ENGINEERING"]
    
    subgraph FE[FEATURE ENGINEERING]
        BlockA["Block A: Rolling Windows (30 feats)<br>10 signals x {mean, std, deriv}<br>window=5, stride=2"]
        BlockB["Block B: FFT Spectral (25 feats)<br>5 signals x top-5 coeffs<br>{EAR_L, EAR_R, rPPG, flow, MAR}"]
        BlockC["Block C: Behavioural Aggs (3 feats)<br>blink_rate, gaze_aversion_rate, face_detection_rate"]
    end
    
    FE --> FinalOut["Result: (30, 58) engineered features per video"]
```
