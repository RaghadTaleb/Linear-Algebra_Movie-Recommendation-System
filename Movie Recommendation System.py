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
