import numpy as np

t = np.array([5, 3, 1, 3])  
users = {
    "U2": np.array([5, 4, 1, 2]),
    "U3": np.array([5, 2, 1, 4]),
    "U4": np.array([1, 2, 5, 4]),
    "U5": np.array([2, 1, 4, 5]),
    "U6": np.array([4, 4, 2, 2]),
    "U7": np.array([1, 5, 4, 1])
}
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
