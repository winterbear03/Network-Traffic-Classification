import pandas as pd
import os

# Ensure this script is outside the directory named "exam".
# So your filepath is "exam/2202205056.txt".

print("Please put your text file in an EMPTY directory named 'exam'!")
print("The result will should be saved in 'exam/2202205056.txt'")

try:
    # Automatically find the filename in the "exam" directory
    exam_dir = 'exam/'
    files = [f for f in os.listdir(exam_dir) if not f.startswith('.')]

    # Ensure the directory contains exactly one file
    if len(files) != 1:
        raise ValueError("The 'exam' directory must contain exactly ONE file.")

    filename = os.path.join(exam_dir, files[0])
    pred_df = pd.read_csv(filename, sep=',', header=0)
    student_id = os.path.splitext(files[0])[0]
    print('-----Student ID: {}-----'.format(student_id))

    preds = pred_df['result']
    print(preds.value_counts())
    print('----- end -----')
except Exception as e:
    print(f"Error: {e}")
