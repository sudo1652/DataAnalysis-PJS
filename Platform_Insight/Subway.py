import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

flow = pd.read_csv('seoulmetro_hourly_2025.csv', encoding='cp949')
area = pd.read_csv('seoulmetro_platform_area_20250310.csv', encoding='cp949')
print(flow.shape, area.shape)
print(flow.head(3))
print(area.head(3))

print(flow.isnull().sum())
print(area.isnull().sum())
print('중복 행', flow.duplicated().sum(), area.duplicated().sum())
flow = flow.dropna().drop_duplicates()
area = area.dropna().drop_duplicates()

flow = flow[flow['호선'] == '2호선'].copy()
area = area[area['호선'] == 2].copy()
for name in area['역명']:
    match = flow['역명'].str.contains(name + '(', regex=False)
    flow.loc[match, '역명'] = name

hours = flow.loc[:, '06-07시간대':'23-24시간대'].columns
totals = flow.groupby(['수송일자', '역명'], sort=True)[hours].sum().reset_index()
rows = []
for row in totals.values:
    hour = 6
    for count in row[2:]:
        rows.append([row[0], row[1], hour, count])
        hour += 1
df = pd.DataFrame(rows, columns=['날짜', '역명', '시간', '승하차합계'])
station_area = area.set_index('역명')['승강장면적']
df['승강장면적'] = df['역명'].map(station_area)

df['PLI'] = df['승하차합계'] / df['승강장면적']
dates = df['날짜'].drop_duplicates()
weekdays = {}
for date in dates:
    weekdays[date] = pd.to_datetime(date).strftime('%w')
df['요일'] = df['날짜'].map(weekdays)
print('역 수', len(df['역명'].drop_duplicates()), '분석 행', len(df))
print('면적 누락', df['승강장면적'].isnull().sum())
print(df.head())

train_dates, test_dates = train_test_split(dates, test_size=61, shuffle=False)
first_test_date = test_dates.iloc[0]
train = df[df['날짜'] < first_test_date]
test = df[df['날짜'] >= first_test_date].copy()
print('학습', train_dates.iloc[0], train_dates.iloc[-1], len(train))
print('평가', first_test_date, test_dates.iloc[-1], len(test))

numbers = train[['승하차합계', '승강장면적', 'PLI']].copy()
numbers.columns = ['Passengers', 'Area', 'PLI']
sns.heatmap(numbers.corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.show()

features = ['역명', '요일', '시간']
X_train = pd.get_dummies(train[features], columns=features, drop_first=True)
X_test = pd.get_dummies(test[features], columns=features, drop_first=True)
y_train = train['PLI']
y_test = test['PLI']

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

mse = mean_squared_error(y_test, pred)
print('MAE', round(mean_absolute_error(y_test, pred), 4))
print('MSE', round(mse, 4))
print('RMSE', round(mse ** 0.5, 4))
print('R²', round(r2_score(y_test, pred), 4))

test['예측PLI'] = pred
station = input('2호선 역명을 입력하세요 (예: 강남): ')
date = input('2025-11-01 ~ 2025-12-31의 기간 중, 하루를 입력하세요 (예: 2025-11-18): ')
example = test[(test['역명'] == station) & (test['날짜'] == date)]
print('시간대별 PLI (시간은 시작 시각, 06~23시)')
print(example[['시간', '예측PLI', 'PLI']].round(3))
if len(example) > 0:
    day_flow = flow[(flow['역명'] == station) & (flow['수송일자'] == date)]
    print('시간별로 구분되지 않은 승하차 합계(명)')
    print(day_flow[['06시이전', '24시이후']].sum())
    hour_labels = example['시간'].astype(str)
    plt.plot(hour_labels, example['PLI'], 'o-', label='Observed PLI')
    plt.plot(hour_labels, example['예측PLI'], 's--', label='Linear regression')
    plt.title(date + ' | Hourly platform load')
    plt.xlabel('Hour (start)')
    plt.ylabel('PLI (passengers per square meter per hour)')
    plt.legend()
    plt.show()

if len(example) == 0:
    print('12번 셀에서 평가 기간의 날짜와 2호선 역명을 확인하세요.')
else:
    answer = input('희망 시작 시각을 정수로 입력하세요 (6~23, 예: 8): ')
    if answer in example['시간'].astype(str).values or answer in ['06', '07', '08', '09']:
        hour = int(answer)
        candidates = example[(example['시간'] >= hour - 1) & (example['시간'] <= hour + 1)]
        print(candidates[['시간', '예측PLI']].round(3))
        best = candidates.iloc[0]
        for i in range(1, len(candidates)):
            row = candidates.iloc[i]
            if row['예측PLI'] < best['예측PLI']:
                best = row
        print(station, date, '희망', hour, '시 → 추천', best['시간'], '시')
    else:
        print('6부터 23까지의 정수를 입력하세요.')

ranking = pd.DataFrame()
ranking['연간승하차'] = df.groupby('역명')['승하차합계'].sum()
ranking['평균PLI'] = df.groupby('역명')['PLI'].mean()
ranking['승하차 인원 순위'] = 0
ranking['면적 대비 PLI 순위'] = 0
for name in ranking.index:
    ranking.loc[name, '승하차 인원 순위'] = 1 + (ranking['연간승하차'] > ranking.loc[name, '연간승하차']).sum()
    ranking.loc[name, '면적 대비 PLI 순위'] = 1 + (ranking['평균PLI'] > ranking.loc[name, '평균PLI']).sum()
stations = ['잠실', '홍대입구', '신도림']
columns = ['승하차 인원 순위', '면적 대비 PLI 순위']
print(ranking.loc[stations, columns])
