# Low-Elo League of Legends: Yone Match Outcome Prediction

This project analyzes 100 of my own ranked solo-queue Yone games played in low-elo (Iron-Gold range). 
The analysis begins with per-minute normalization, then univariate screening consisting of Welch t-tests with Cohen’s d, point-biserial correlations, and univariate logistic regression all with FDR correction, then multivariate logistic regression with VIF trimming, and finally model validation using ROC/AUC with Youden’s J and a sensitivity flloor constraint.

**IMPORTANT: Known Mistakes**

As I conducted this project last year before my master's at UChicago, there are multiple errors with my approach and application that I have identified:
1. The features I observed were all post-game statistics, making the model descriptive and not predictive, so my whole framing was off
2. Inhibitor takes are very close to actually winning in most games, and is also a consequence of winning (you can't win without taking at least one inhibitor). Should use a snapshot of live-game instead (and exclude inhibitors taken).
3. Manually selecting correlated variables to remove was a subjective decision I did, so the p-values are optimistic 
4. Games aren't independent. My skill for each game is related to the previous games played, and matchmaking itself creates some streaks and dependence on games.
5. Test size was not very large so my AUC is pretty uncertain as well. Need a lot more data upfront to ensure my test size is also large enough or utilize cross-validation.

There are definitely more errors I made with this project as well! This list is not comprehensive. 

To set up the environment, create and activate a virtual environment and install the requirements in the command prompt:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
The dataset `yone_soloq_100games.csv` is already included in the `data` folder. 

To run the analysis, execute: 
```bash
python src/analysis.py 
```
The final paper with findings is a PDF in the `paper` folder.

**Final Results**
- Validation AUC: 0.865
- Validation Youden’s J: 0.708
- Validation cutoff: 0.662 (with sensitivity ≥ 0.7 floor)
- Test AUC: 0.812
- Test sensitivity: 0.583
- Test specificity: 0.875
- Test Youden’s J: 0.458


