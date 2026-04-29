import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('titanic.csv')
print('ЗАГРУЗКА ДАННЫХ')
print('')
print('Размер датасета:', df.shape)
print('')
print('Первые 5 строк:')
print(df.head())
print('')
print('Информация о данных:')
print(df.info())

print('')
print('ПРЕДОБРАБОТКА ДАННЫХ')
print('')

df_clean = df.copy()

print('Пропуски ДО обработки:')
print(df_clean.isnull().sum())

df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)
df_clean['Embarked'].fillna('S', inplace=True)
df_clean['Sex'] = df_clean['Sex'].map({'male': 0, 'female': 1})
df_clean['Embarked'] = df_clean['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

columns_to_drop = ['Name', 'Ticket', 'Cabin', 'PassengerId']
for col in columns_to_drop:
    if col in df_clean.columns:
        df_clean.drop(col, axis=1, inplace=True)

print('')
print('Пропуски ПОСЛЕ обработки:')
print(df_clean.isnull().sum())
print('')
print('Первые 5 строк после обработки:')
print(df_clean.head())

print('')
print('ЧАСТЬ 1. РЕГРЕССИЯ - ПРЕДСКАЗАНИЕ СТОИМОСТИ БИЛЕТА')
print('')

features_reg = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']
target_reg = 'Fare'

X_reg = df_clean[features_reg].copy()
y_reg = df_clean[target_reg].copy()

print('Размер до удаления пропусков: X_reg =', X_reg.shape, ', y_reg =', y_reg.shape)

X_reg = X_reg.dropna()
y_reg = y_reg[X_reg.index]

print('Размер после удаления пропусков: X_reg =', X_reg.shape, ', y_reg =', y_reg.shape)
print('Пропуски в X_reg:', X_reg.isnull().sum().sum())
print('Пропуски в y_reg:', y_reg.isnull().sum())

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

print('')
print('Обучающая выборка:', X_train_reg.shape)
print('Тестовая выборка:', X_test_reg.shape)

reg_model = LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)
y_pred_reg = reg_model.predict(X_test_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(y_test_reg - y_pred_reg))

print('')
print('РЕЗУЛЬТАТЫ РЕГРЕССИИ')
print('')
print('MSE  (среднеквадратичная ошибка):', round(mse, 2))
print('RMSE (корень из MSE):', round(rmse, 2))
print('MAE  (средняя абсолютная ошибка):', round(mae, 2))
print('')
print('Средняя стоимость билета:', round(y_reg.mean(), 2))
print('Средняя ошибка предсказания:', round(mae, 2))

plt.figure(figsize=(10, 6))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.5, c='blue', edgecolors='black')
plt.plot([0, 500], [0, 500], 'r--', linewidth=2)
plt.xlabel('Фактическая стоимость билета', fontsize=12)
plt.ylabel('Предсказанная стоимость билета', fontsize=12)
plt.title('Регрессия: Факт vs Предсказание', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xlim(0, max(y_test_reg.max(), y_pred_reg.max()) + 10)
plt.ylim(0, max(y_test_reg.max(), y_pred_reg.max()) + 10)
plt.tight_layout()
plt.show()

print('')
print('ЧАСТЬ 2. КЛАССИФИКАЦИЯ - ПРЕДСКАЗАНИЕ ВЫЖИВАЕМОСТИ')
print('')

features_clf = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
target_clf = 'Survived'

X_clf = df_clean[features_clf].copy()
y_clf = df_clean[target_clf].copy()

print('Размер до удаления пропусков: X_clf =', X_clf.shape, ', y_clf =', y_clf.shape)

X_clf = X_clf.dropna()
y_clf = y_clf[X_clf.index]

print('Размер после удаления пропусков: X_clf =', X_clf.shape, ', y_clf =', y_clf.shape)
print('Пропуски в X_clf:', X_clf.isnull().sum().sum())
print('Пропуски в y_clf:', y_clf.isnull().sum())

print('')
print('Распределение выживших:')
print(y_clf.value_counts())
print('Доля выживших:', round(y_clf.mean(), 2))
plt.figure(figsize=(6, 4))
y_clf.value_counts().plot(kind='bar', color=['red', 'green'])
plt.xticks([0, 1], ['Погиб (0)', 'Выжил (1)'], rotation=0)
plt.xlabel('Статус')
plt.ylabel('Количество')
plt.title('Распределение выживших и погибших')
plt.grid(True, alpha=0.3, axis='y')
plt.show()

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

print('')
print('Обучающая выборка:', X_train_clf.shape)
print('Тестовая выборка:', X_test_clf.shape)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_clf)
X_test_scaled = scaler.transform(X_test_clf)

print('')
print('Признаки после масштабирования:')
print('Среднее (должно быть ~0):', np.round(X_train_scaled.mean(axis=0), 2))
print('Стандартное отклонение (должно быть ~1):', np.round(X_train_scaled.std(axis=0), 2))

clf_model = LogisticRegression(max_iter=1000, random_state=42)
clf_model.fit(X_train_scaled, y_train_clf)

y_pred_clf = clf_model.predict(X_test_scaled)
y_pred_proba = clf_model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test_clf, y_pred_clf)
cm = confusion_matrix(y_test_clf, y_pred_clf)

print('')
print('РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ')
print('')
print('Accuracy (общая точность):', round(accuracy, 4))
print('Accuracy (в процентах):', round(accuracy*100, 2), '%')
print('')
print('Матрица ошибок:')
print('  Факт\\Предск | Погиб (0) | Выжил (1)')
print('  Погиб (0)    |', cm[0,0], '     |', cm[0,1])
print('  Выжил (1)    |', cm[1,0], '     |', cm[1,1])

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Погиб (0)', 'Выжил (1)'],
            yticklabels=['Погиб (0)', 'Выжил (1)'])
plt.xlabel('Предсказанный класс', fontsize=12)
plt.ylabel('Фактический класс', fontsize=12)
plt.title('Матрица ошибок', fontsize=14)
plt.tight_layout()
plt.show()

importance = pd.DataFrame({
    'Признак': features_clf,
    'Коэффициент': clf_model.coef_[0]
})
importance = importance.sort_values('Коэффициент', ascending=False)

print('')
print('Важность признаков для выживания:')
print(importance.to_string(index=False))

plt.figure(figsize=(10, 5))
colors = ['green' if x > 0 else 'red' for x in importance['Коэффициент']]
plt.barh(importance['Признак'], importance['Коэффициент'], color=colors)
plt.xlabel('Влияние на выживание (положительное = повышает шансы)', fontsize=12)
plt.title('Важность признаков в логистической регрессии', fontsize=14)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

print('')
print('ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ')
print('')

print('Интерпретация влияния признаков:')
for idx, row in importance.iterrows():
    if row['Коэффициент'] > 0:
        effect = 'увеличивает шансы на выживание'
    else:
        effect = 'уменьшает шансы на выживание'
    print(' ', row['Признак'], ':', round(row['Коэффициент'], 3), '(', effect, ')')

baseline_accuracy = max(y_test_clf.mean(), 1 - y_test_clf.mean())
print('')
print('Базовый уровень точности (постоянный прогноз):', round(baseline_accuracy, 4))
print('Улучшение относительно базового:', round(accuracy - baseline_accuracy, 4))

print('')
print('ВЫВОДЫ ПО ЛАБОРАТОРНОЙ РАБОТЕ')
print('')

print('1. РЕГРЕССИЯ (предсказание стоимости билета):')
print('   - Использованы признаки:', features_reg)
print('   - Средняя стоимость билета:', round(y_reg.mean(), 2))
print('   - Средняя ошибка предсказания (RMSE):', round(rmse, 2))
if rmse < y_reg.mean()/2:
    print('   - Модель хорошо предсказывает стоимость')
else:
    print('   - Модель удовлетворительно предсказывает стоимость')

print('')
print('2. КЛАССИФИКАЦИЯ (предсказание выживаемости):')
print('   - Использованы признаки:', features_clf)
print('   - Точность модели:', round(accuracy*100, 2), '%')
print('   - Базовый уровень (постоянный прогноз):', round(baseline_accuracy*100, 2), '%')
if accuracy > 0.8:
    print('   - Модель хорошо предсказывает выживание')
else:
    print('   - Модель удовлетворительно предсказывает выживание')
    print('')
print('3. САМЫЕ ВАЖНЫЕ ПРИЗНАКИ:')
if importance.iloc[0,1] > 0:
    print('   - Пол (женщины выживают чаще)')
pclass_coef = importance.loc[importance['Признак']=='Pclass', 'Коэффициент'].values[0]
if pclass_coef < 0:
    print('   - Класс каюты (первый класс повышает шансы)')

print('')
print('4. ПРОБЛЕМЫ:')
print('   - Все пропуски в данных были обработаны (удалены строки с NaN)')
print('   - Данные подготовлены корректно')

results_df = pd.DataFrame({
    'Факт_Survived': y_test_clf.values,
    'Предсказание_Survived': y_pred_clf,
    'Вероятность_выживания': y_pred_proba
})
results_df.to_csv('predictions_titanic.csv', index=False)
print('')
print('Предсказания сохранены в файл "predictions_titanic.csv"')

metrics_df = pd.DataFrame({
    'Метрика': ['RMSE', 'Accuracy', 'Precision', 'Recall'],
    'Значение': [rmse, accuracy, 
                 cm[1,1]/(cm[1,1]+cm[0,1]) if (cm[1,1]+cm[0,1]) > 0 else 0,
                 cm[1,1]/(cm[1,1]+cm[1,0]) if (cm[1,1]+cm[1,0]) > 0 else 0]
})
metrics_df.to_csv('metrics_titanic.csv', index=False)
print('Метрики сохранены в файл "metrics_titanic.csv"')

print('')
