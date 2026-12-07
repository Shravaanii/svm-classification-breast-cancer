# runs the whole project in order: prepare -> feature selection -> models
# run:  python src/run_all.py   (or run_all.sh / run_all.bat)

import prepare_data
import feature_selection
import model

if __name__ == "__main__":
    print("=== 1. preparing data ===")
    prepare_data.main()
    print("\n=== 2. feature selection (train set only) ===")
    feature_selection.main()
    print("\n=== 3. SVM models ===")
    model.main()
