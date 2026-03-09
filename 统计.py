import csv
import collections
import matplotlib.pyplot as plt

# 读取CSV文件
data = []
with open('C:\\Users\\15368\\Desktop\\2202205056 (3).csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    # 如果文件有标题行，使用next跳过第一行
    next(reader, None)  # 跳过第一行标题
    for row in reader:
        if len(row) > 0:  # 确保行中有数据
            data.append(row[0])  # 只取第一列数据

# 打印读取的数据以检查
print("读取的第一列数据：", data[:5])  # 打印前5个数据进行检查

# 计算每个元素的个数
counter = collections.Counter(data)

# 打印统计结果
print("统计结果：")
for label, size in counter.items():
    print(f"{label}: {size}")

# 生成统计结果
labels = counter.keys()
sizes = counter.values()

# 绘制饼状图
plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.axis('equal')

# 显示图表
plt.show()