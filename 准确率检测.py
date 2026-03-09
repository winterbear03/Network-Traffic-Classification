import pandas as pd
def calculate_column_match_rate(file_path):
    """
    计算CSV文件中第二列和第三列的匹配率

    :param file_path: CSV文件的路径
    :return: 匹配率（如果计算成功），否则返回None
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(file_path)

        # 检查数据框是否至少有两列
        if len(df.columns) < 3:
            print("文件中的列数少于3，无法计算匹配率")
            return None

        # 提取第二列和第三列数据
        column2 = df.iloc[:, 1]
        column3 = df.iloc[:, 2]

        # 计算匹配的数量
        match_count = (column2 == column3).sum()

        # 计算总数量
        total_count = len(df)

        # 计算匹配率
        match_rate = match_count / total_count

        return match_rate

    except FileNotFoundError:
        # 处理文件未找到的错误
        print(f"指定的文件 '{file_path}' 未找到")
        return None
    except Exception as e:
        # 处理其他可能的异常
        print(f"发生错误: {e}")
        return None


if __name__ == "__main__":
    # 要处理的CSV文件路径
    file_path = r'C:\Users\15368\Desktop\2202205056 (7).csv'
    match_rate = calculate_column_match_rate(file_path)
    if match_rate is not None:
        print(f"第二列和第三列的匹配率为: {match_rate * 100:.2f}%")