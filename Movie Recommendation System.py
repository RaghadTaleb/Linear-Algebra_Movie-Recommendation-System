import numpy as np
 
users = np.array([
    [5, 3, 1, 3, np.nan],  # U1
    [5, 4, 1, 2, 4],       # U2
    [5, 2, 1, 4, 2],       # U3
    [1, 2, 5, 4, 3],       # U4
    [2, 1, 4, 5, 2],       # U5
    [4, 4, 2, 2, 5],       # U6
    [1, 5, 4, 1, 2],       # U7
    [1, 2, 5, 4, 3],       # U8
])
def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
  
t = users[0, :4]
scores = []
for i in range(1, 7):
    s = cosine(t, users[i, :4])        #  حساب التشابه باستخدام أول 4 أفلام لأنه المستخدم الأول اللي بدنا نقارن معه في عنده فلم فارغ من التقييم
    print(f"U{i+1}: {s:.4f}")      # طباعة اسم المستخدم والنتيجة لأقرب 4 خانات
    scores.append((s, f"U{i+1}"))  # حفظ الرقم أولاً عشان يسهل الترتيب
  
# ترتيب النتائج من الأعلى تشابهاً إلى الأقل
scores.sort(reverse=True)
print("Sorted:", scores)
الجزء الثالث كود اية 

import numpy as np

# 1. إنشاء مصفوفة التقييمات
R = np.array([
    [5, 3, 1, 3, np.nan],
    [5, 4, 1, 2, 4],
    [5, 2, 1, 4, 2],
    [1, 2, 5, 4, 3],
    [2, 1, 4, 5, 2],
    [4, 4, 2, 2, 5],
    [1, 5, 4, 1, 2],
    [1, 2, 5, 4, 3]
], dtype=float)

# 2. تحديد متجه الهدف والمصفوفة A
t = R[0, :4]
A = np.column_stack((R[1, :4], R[2, :4]))

# 3. حساب المعادلات الطبيعية
AT = A.T
ATA = AT @ A
ATt = AT @ t

# 4. حساب الأوزان
w = np.linalg.inv(ATA) @ ATt

# 5. التنبؤ بالتقييم المفقود
prediction = w @ R[1:3, 4]

# 6. التحقق من الحل وحساب المتوسط
verification = A @ w
simple_average = np.mean(R[1:3, 4])

# 7. عرض النتائج
for name, value in [
    ("مصفوفة A", A),
    ("متجه الهدف t", t),
    ("منقول المصفوفة A", AT),
    ("حاصل ضرب A المنقولة في A", ATA),
    ("حاصل ضرب A المنقولة في t", ATt),
    ("الأوزان", w),
    ("التقييم المتوقع للمستخدم U1 في الفيلم M5", prediction),
    ("التحقق من الحل", verification),
    ("المتوسط الحسابي البسيط", simple_average),
    ("المحدد", np.linalg.det(ATA)),
    ("معكوس ATA", np.linalg.inv(ATA))
]:
    print(f"\n{name}:")
    print(value)

