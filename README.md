# 🎓 Reinforcement Learning - BCSE432E

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)
![VIT](https://img.shields.io/badge/VIT-Chennai-orange.svg)

**Multi-Armed Bandit Problem Implementation**  
*Winter Semester 2025-26*

[View Tutorial](multi_armed_bandit.html) • [Report Issue](https://github.com/shkshreyas/Reinforcement-Learning/issues) • [View Code](LAB1_MAB_Random_EpsilonGreedy.py)

</div>

---

## 👤 Student Information

**Name:** SHREYAS KUMAR  
**Registration No:** 23BAI1008  
**Course:** BCSE432E - Reinforcement Learning  
**Institution:** VIT Chennai  
**Semester:** Winter 2025-26

---

## 📋 Table of Contents

- [About](#about)
- [LAB-1: Multi-Armed Bandit](#lab-1-multi-armed-bandit)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Algorithms Implemented](#algorithms-implemented)
- [Results](#results)
- [Files Structure](#files-structure)
- [Visualization](#visualization)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 About

This repository contains implementations and assignments for the **Reinforcement Learning** course (BCSE432E) at VIT Chennai. The focus is on exploring various reinforcement learning algorithms, starting with the classic **Multi-Armed Bandit Problem**.

### What is the Multi-Armed Bandit Problem?

The Multi-Armed Bandit (MAB) problem is a classic reinforcement learning challenge that demonstrates the **exploration vs. exploitation dilemma**. Imagine you're at a casino with multiple slot machines (bandits), each with unknown payout rates. Your goal is to maximize your total reward by deciding which machines to play and when.

**Real-world Applications:**
- 🎯 Online Advertising (A/B Testing)
- 🔬 Clinical Trials
- 📱 Recommendation Systems
- 🎮 Game AI
- 💰 Portfolio Optimization

---

## 🔬 LAB-1: Multi-Armed Bandit

### Objective

Implement and compare **Random Selection** and **Epsilon-Greedy** algorithms to solve the Multi-Armed Bandit problem in the context of ad selection, demonstrating how intelligent exploration-exploitation strategies outperform random choices.

### Problem Statement

You have two advertisements (A and B) to show to website visitors:
- **Ad A:** True CTR = 28%
- **Ad B:** True CTR = 65%

**Goal:** Maximize total clicks over 1,000 trials while learning which ad performs better, without prior knowledge of the actual CTRs.

### Key Concepts

- **CTR (Click-Through Rate):** Ratio of clicks to impressions
- **Regret:** Cumulative opportunity cost of not always choosing the best option
- **Exploration:** Testing different options to learn their performance
- **Exploitation:** Using gathered knowledge to select the best option

---

## ✨ Features

### ✅ Implemented Algorithms

1. **Random Selection**
   - Baseline algorithm with 50-50 random selection
   - No learning mechanism
   - High cumulative regret

2. **Epsilon-Greedy (ε-Greedy)**
   - Two-phase strategy: initial exploration + exploitation
   - Configurable exploration rate (ε = 0.05 default)
   - Significantly reduced regret (~89% improvement)

### 🎨 Visualization Features

- Professional matplotlib plots with no text overlap
- Comprehensive 6-subplot comparison
- High-quality PNG output (300 DPI)
- Student credentials watermarked
- Clean, publication-ready graphics

### 🌐 Interactive HTML Tutorial

- Beautiful dark-themed tutorial page
- Syntax-highlighted code blocks
- Embedded visualizations
- Non-copyable watermarks
- Responsive design

---

## 🚀 Installation

### Prerequisites

```bash
Python 3.8+
```

### Required Libraries

```bash
pip install numpy pandas scipy matplotlib
```

Or using conda:

```bash
conda install numpy pandas scipy matplotlib
```

### Clone Repository

```bash
git clone https://github.com/shkshreyas/Reinforcement-Learning.git
cd Reinforcement-Learning
```

---

## 💻 Usage

### Run LAB-1 Simulation

```bash
python LAB1_MAB_Random_EpsilonGreedy.py
```

**Expected Output:**
1. Console output with detailed algorithm performance
2. Interactive comparison plots (close windows to continue)
3. Saved PNG visualization (`LAB1_MAB_Comparison.png`)
4. Performance comparison table
5. Conclusions and analysis

### View HTML Tutorial

```bash
# Open in default browser
start multi_armed_bandit.html
```

Or simply double-click the HTML file to open in your browser.

---

## 🧮 Algorithms Implemented

### 1. Random Selection

**Strategy:** Randomly select ads with equal probability (50%-50%)

```python
random_ad = np.random.choice(['A', 'B'], p=[0.5, 0.5])
```

**Characteristics:**
- ❌ No learning from past results
- ❌ Both ads shown equally regardless of performance
- ❌ Regret accumulates linearly (~185 after 1000 trials)
- ✅ Simple to implement
- ✅ Unbiased baseline for comparison

**Results:**
- Total Reward: ~465 clicks
- Total Regret: ~185
- Ad Selection: 50% A, 50% B

---

### 2. Epsilon-Greedy

**Strategy:** Initial exploration followed by exploitation with occasional exploration

**Phase 1: Initial Exploration (100 trials)**
```python
# Randomly test both ads
for trial in range(100):
    ad = np.random.choice(['A', 'B'], p=[0.5, 0.5])
    # Record results...

# Select winner based on highest CTR
winner = ad_with_highest_ctr
```

**Phase 2: Exploitation with ε-Greedy**
```python
# With probability (1-ε), choose winner
# With probability ε, explore randomly
if random.random() < epsilon:
    ad = random_choice()  # Explore
else:
    ad = winner  # Exploit
```

**Characteristics:**
- ✅ Learns from initial data
- ✅ Balances exploration and exploitation
- ✅ Much lower regret (~20 after 1000 trials)
- ✅ Focuses on better-performing ad (95% selection rate)
- ⚙️ Configurable ε parameter for tuning

**Results:**
- Total Reward: ~630 clicks
- Total Regret: ~20
- Ad Selection: 5% A, 95% B
- **Performance:** 35% more clicks, 89% less regret

---

## 📊 Results

### Performance Comparison

| Metric | Random Selection | Epsilon-Greedy | Improvement |
|--------|-----------------|----------------|-------------|
| **Total Reward** | ~465 clicks | ~630 clicks | **+35%** ✅ |
| **Total Regret** | ~185 | ~20 | **-89%** ✅ |
| **Ad A Selection** | 50% | 5% | Optimal ✅ |
| **Ad B Selection** | 50% | 95% | **Optimal** ✅ |
| **Efficiency** | Low ❌ | High ✅ | Significant |

### Key Findings

1. **Epsilon-Greedy is Superior**
   - Achieves significantly higher total reward
   - Minimizes regret through intelligent learning
   - Successfully identifies and exploits the better option

2. **Exploration-Exploitation Trade-off**
   - Initial exploration (100 trials) provides valuable data
   - Small continued exploration (5%) guards against errors
   - Balance can be tuned via ε parameter

3. **Practical Implications**
   - Small ε (0.05) works well for stable environments
   - Can adjust based on uncertainty and risk tolerance
   - Applicable to real-world A/B testing scenarios

---

## 📁 Files Structure

```
Reinforcement-Learning/
│
├── LAB1_MAB_Random_EpsilonGreedy.py    # Main implementation ⭐
├── LAB1_MAB_Comparison.png             # Generated visualization
├── multi_armed_bandit.html             # Interactive tutorial
├── README.md                           # This file
├── FINAL_SUMMARY.md                    # Session summary
└── CHANGES_MADE.md                     # Change log
```

### File Descriptions

| File | Description | Size |
|------|-------------|------|
| `LAB1_MAB_Random_EpsilonGreedy.py` | Complete Python implementation with both algorithms | ~20 KB |
| `LAB1_MAB_Comparison.png` | High-quality comparison visualization | ~481 KB |
| `multi_armed_bandit.html` | Beautiful tutorial with explanations | ~55 KB |
| `README.md` | Repository documentation (this file) | ~15 KB |

---

## 📈 Visualization

The implementation generates comprehensive visualizations:

### Generated Plots (6 subplots):

1. **Top Row:** Individual cumulative regret curves
   - Random Selection: Linear growth
   - Epsilon-Greedy: Slow growth, plateaus early

2. **Middle Row:** Ad selection distribution
   - Random: 50-50 split
   - Epsilon-Greedy: 95-5 split (favoring better ad)

3. **Bottom Left:** Direct regret comparison
   - Clear superiority of Epsilon-Greedy

4. **Bottom Right:** Total reward comparison
   - Epsilon-Greedy achieves ~35% more clicks

### Features:
- ✅ No text overlap (fixed with proper spacing)
- ✅ Professional appearance
- ✅ 300 DPI quality
- ✅ Watermarked with student credentials
- ✅ Publication-ready

---

## 🎓 Learning Outcomes

After completing LAB-1, you will understand:

✅ The Multi-Armed Bandit problem and its applications  
✅ Exploration vs. Exploitation trade-off  
✅ How Random Selection works (and its limitations)  
✅ How Epsilon-Greedy improves performance  
✅ How to measure algorithm performance (regret, reward)  
✅ Practical applications in online advertising  
✅ Implementation using NumPy, Pandas, and Matplotlib  

---

## 🛠️ Technologies Used

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=plotly&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)

</div>

---

## 📚 References

1. **Multi-Armed Bandit Problem**
   - [Wikipedia](https://en.wikipedia.org/wiki/Multi-armed_bandit)

2. **Reinforcement Learning: An Introduction**
   - Sutton & Barto (2018)

3. **Tutorial Reference**
   - [Ruslan Klymentiev's MAB Tutorial](https://rklymentiev.com/tutorial/mab-problem/)

---

## 🤝 Contributing

This is an academic repository for coursework. However, suggestions and improvements are welcome!

### How to Contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📝 License

This project is part of academic coursework at VIT Chennai.

**For Educational Purposes Only**

---

## 📧 Contact

**SHREYAS KUMAR**  
Registration No: 23BAI1008  
VIT Chennai

- 📧 Email: [Contact via GitHub](https://github.com/shkshreyas)
- 💼 GitHub: [@shkshreyas](https://github.com/shkshreyas)
- 🌐 Repository: [Reinforcement-Learning](https://github.com/shkshreyas/Reinforcement-Learning)

---

## 🏆 Acknowledgments

- **Course:** BCSE432E - Reinforcement Learning
- **Institution:** VIT Chennai
- **Semester:** Winter 2025-26
- **Assignment:** LAB-1 - Multi-Armed Bandit Problem

---

<div align="center">

### ⭐ Star this repository if you found it helpful!

**Made with ❤️ by SHREYAS KUMAR**

[![GitHub](https://img.shields.io/badge/GitHub-shkshreyas-181717?style=for-the-badge&logo=github)](https://github.com/shkshreyas)

</div>

---

## 📅 Version History

### v1.0.0 - December 15, 2025
- ✅ Initial release
- ✅ LAB-1 implementation (Random Selection & Epsilon-Greedy)
- ✅ Comprehensive visualization with no text overlap
- ✅ Interactive HTML tutorial
- ✅ Complete documentation

---

**Last Updated:** December 15, 2025  
**Status:** ✅ Active Development  
**Course:** BCSE432E - Reinforcement Learning  
**Institution:** VIT Chennai
