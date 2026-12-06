# =====================================================================
# STREAMLIT DEMO: PHÂN TÍCH DỮ LIỆU BÁN XE ĐẠP TOÀN CẦU 2013 - 2023
# Thứ tự demo:  Đặt vấn đề -> Xử lý dữ liệu -> Show biểu đồ -> Kết quả mô hình
# Chạy:  streamlit run streamlit_demo.py   (file CSV để cùng thư mục)
# =====================================================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title='Demo: Bán xe đạp 2013-2023', page_icon='🚲', layout='wide')
sns.set_theme(style='whitegrid', font_scale=1.1)    # chữ to hơn để dễ nhìn khi trình chiếu

MONTH_ORDER = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
NUM_COLS = ['Order_Quantity', 'Unit_Cost', 'Unit_Price', 'Cost', 'Profit', 'Revenue',
            'Gross_Sales', 'Discount', 'Rating', 'Delivery_Time', 'Shipping_Cost',
            'Shipping_Weight', 'Customer_Age']


# ---------------------------------------------------------------------
# 1. ĐỌC + LÀM SẠCH DỮ LIỆU (chạy 1 lần nhờ cache)
# ---------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('bike_sales_data_world_2013_2023.csv')
    info = {'rows_raw': len(df)}

    # (1) THIẾU: 'None' trong Insurance bị pandas hiểu nhầm là rỗng -> điền lại
    info['missing_insurance'] = int(df['Insurance'].isna().sum())
    df['Insurance'] = df['Insurance'].fillna('None')

    # (2) TRÙNG: xóa các dòng giống hệt nhau
    info['duplicated'] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # (3) OUTLIERS a: quốc gia chỉ có vài dòng và không khớp bang -> nhập sai
    country_count = df['Country'].value_counts()
    wrong_countries = country_count[country_count <= 100].index
    info['wrong_example'] = df[df['Country'].isin(wrong_countries)][['Country', 'State', 'Product_Category', 'Revenue']].head(5)
    rows_before = len(df)
    df = df[~df['Country'].isin(wrong_countries)].copy()
    info['wrong_country'] = rows_before - len(df)

    # Tạo cột mới
    df['Gross_Sales'] = df['Unit_Price'] * df['Order_Quantity']
    df['Profit_Margin'] = df['Profit'] / df['Revenue'] * 100

    # (3) OUTLIERS b: doanh thu lớn bất thường theo quy tắc IQR
    Q1, Q3 = df['Revenue'].quantile(0.25), df['Revenue'].quantile(0.75)
    info['upper'] = Q3 + 1.5 * (Q3 - Q1)
    big = df[df['Revenue'] > info['upper']]
    info['outliers'] = len(big)
    info['outliers_bikes'] = int((big['Product_Category'] == 'Bikes').sum())
    info['negative_profit'] = int((df['Profit'] < 0).sum())
    info['rows_clean'] = len(df)
    return df, info


# ---------------------------------------------------------------------
# 2. HUẤN LUYỆN 2 MÔ HÌNH HỒI QUY (train 80% / test 20%)
# ---------------------------------------------------------------------
@st.cache_resource
def train_models(_df):
    y = _df['Revenue']
    X1 = _df[['Order_Quantity', 'Unit_Price']]      # mô hình 1
    X2 = _df[['Gross_Sales']]                        # mô hình 2

    X1_train, X1_test, y_train, y_test = train_test_split(X1, y, test_size=0.2, random_state=42)
    X2_train, X2_test, _, _ = train_test_split(X2, y, test_size=0.2, random_state=42)

    model1 = LinearRegression().fit(X1_train, y_train)
    model2 = LinearRegression().fit(X2_train, y_train)

    def evaluate(model, X_train, X_test):
        pred = model.predict(X_test)
        return {'R2 train': r2_score(y_train, model.predict(X_train)),
                'R2 test': r2_score(y_test, pred),
                'MAE': mean_absolute_error(y_test, pred),
                'RMSE': np.sqrt(mean_squared_error(y_test, pred))}

    results = pd.DataFrame({
        'Mô hình 1 (Order_Quantity + Unit_Price)': evaluate(model1, X1_train, X1_test),
        'Mô hình 2 (Gross_Sales)': evaluate(model2, X2_train, X2_test),
    }).T
    sizes = (len(y_train), len(y_test))
    return model1, model2, results, y_test, model2.predict(X2_test), sizes


df, info = load_data()
model1, model2, results, y_test, pred2, sizes = train_models(df)


# ---------------------------------------------------------------------
# 3. CÁC HÀM VẼ BIỂU ĐỒ (mỗi hàm trả về 1 hình)
# ---------------------------------------------------------------------
def chart_heatmap(d):
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(d[NUM_COLS].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0,
                annot_kws={'size': 8}, ax=ax)
    ax.set_title('Ma trận tương quan giữa các biến số')
    return fig


def chart_corr_revenue(d):
    corr = d[NUM_COLS].corr()['Revenue'].drop('Revenue').sort_values()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    corr.plot(kind='barh', color='steelblue', ax=ax)
    ax.axvline(0, color='black')
    ax.set_title('Tương quan của từng biến với Revenue')
    ax.set_xlabel('Hệ số tương quan r')
    return fig


def chart_year(d):
    by_year = d.groupby('Year')[['Revenue', 'Profit']].sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 5))
    by_year.plot(marker='o', ax=ax)
    ax.set_title('Tổng doanh thu và lợi nhuận theo năm')
    ax.set_ylabel('Triệu')
    ax.set_ylim(0)
    return fig


def chart_category(d):
    cat = d.groupby('Product_Category')[['Revenue', 'Profit']].sum()
    margin = cat['Profit'] / cat['Revenue'] * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    (cat['Revenue'] / 1e6).plot(kind='bar', ax=axes[0], color='steelblue')
    axes[0].set_title('Tổng doanh thu (triệu)')
    margin.plot(kind='bar', ax=axes[1], color='seagreen')
    axes[1].set_title('Tỷ suất lợi nhuận (%)')
    for ax in axes:
        ax.tick_params(axis='x', rotation=0)
        ax.set_xlabel('')
    return fig


def chart_country(d):
    by_country = d.groupby('Country')['Revenue'].sum().sort_values() / 1e6
    fig, ax = plt.subplots(figsize=(10, 5))
    by_country.plot(kind='barh', color='steelblue', ax=ax)
    ax.set_title('Tổng doanh thu theo quốc gia (triệu)')
    ax.set_ylabel('')
    return fig


def chart_subcategory(d):
    top_sub = d.groupby('Sub_Category')['Revenue'].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    (top_sub.sort_values() / 1e6).plot(kind='barh', color='darkorange', ax=ax)
    ax.set_title('Top 10 Sub_Category theo doanh thu (triệu)')
    ax.set_ylabel('')
    return fig


def chart_month(d):
    by_month = d.groupby('Month')['Revenue'].sum().reindex(MONTH_ORDER) / 1e6
    fig, ax = plt.subplots(figsize=(11, 5))
    by_month.plot(kind='bar', color='mediumpurple', ax=ax)
    ax.set_title('Tổng doanh thu theo tháng (triệu)')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=45)
    return fig


def chart_price_revenue(d):
    sample = d.sample(3000, random_state=42)       # lấy 3000 đơn ngẫu nhiên cho đỡ rối
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.scatterplot(data=sample, x='Unit_Price', y='Revenue', hue='Product_Category', alpha=0.5, ax=ax)
    ax.set_title('Unit_Price và Revenue (r ≈ 0.82)')
    return fig


def chart_qty_price(d):
    avg = d.groupby('Product_Category')[['Order_Quantity', 'Unit_Price']].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    avg['Order_Quantity'].plot(kind='bar', ax=axes[0], color='teal')
    axes[0].set_title('Số lượng trung bình mỗi đơn')
    avg['Unit_Price'].plot(kind='bar', ax=axes[1], color='firebrick')
    axes[1].set_title('Giá trung bình mỗi sản phẩm')
    for ax in axes:
        ax.tick_params(axis='x', rotation=0)
        ax.set_xlabel('')
    return fig


# Danh sách biểu đồ: (tên, hàm vẽ, cách đọc, ý nghĩa)
CHARTS = [
    ('1. Ma trận tương quan', chart_heatmap,
     'Màu đỏ đậm = tương quan dương mạnh, xanh = tương quan âm, xám nhạt = gần như không liên quan.',
     'Revenue gắn chặt với Unit_Price, Unit_Cost, Cost, Profit. Các biến giao hàng, đánh giá, giảm giá gần như không liên quan.'),
    ('2. Tương quan với Revenue', chart_corr_revenue,
     'Thanh càng dài sang phải = tương quan dương càng mạnh với Revenue; thanh sang trái = tương quan âm.',
     'Chọn Unit_Price, Order_Quantity, Gross_Sales. Loại Cost, Profit (rò rỉ vì Revenue = Cost + Profit), Unit_Cost (trùng Unit_Price) và các biến r ≈ 0.'),
    ('3. Doanh thu và lợi nhuận theo năm', chart_year,
     'Đường gần nằm ngang nghĩa là doanh số ổn định.',
     'Qua 11 năm doanh thu quanh 7,5–8 triệu và lợi nhuận quanh 2,8–3,0 triệu mỗi năm, không tăng trưởng.'),
    ('4. Nhóm sản phẩm', chart_category,
     'Bên trái là tiền thu về, bên phải là mỗi 100 đồng doanh thu giữ lại được bao nhiêu đồng lãi.',
     'Bikes chiếm 72,5% doanh thu nhưng lãi khoảng 33%. Accessories chỉ 17,7% doanh thu nhưng lãi khoảng 59%. Bán phụ kiện kèm xe để tăng lợi nhuận.'),
    ('5. Quốc gia', chart_country,
     'Thanh càng dài = doanh thu càng lớn.',
     'Mỹ (32,8%) và Úc (25,0%) chiếm gần 58% doanh thu; bốn nước còn lại mỗi nước chỉ khoảng 9–12%.'),
    ('6. Top 10 Sub_Category', chart_subcategory,
     'Xếp hạng nhóm hàng chi tiết theo doanh thu.',
     'Road Bikes (39,1%) và Mountain Bikes (24,8%) chiếm gần 64% doanh thu: hai dòng xe xương sống.'),
    ('7. Doanh thu theo tháng', chart_month,
     'Mỗi cột là tổng doanh thu của tháng đó trong cả 11 năm.',
     'Cao nhất tháng 5, 6 và 12 (khoảng 8,8–9,1 triệu); thấp nhất tháng 7–11 (khoảng 5,7–6,2 triệu). Nên nhập hàng và khuyến mãi trước tháng 5 và tháng 12.'),
    ('8. Unit_Price và Revenue', chart_price_revenue,
     'Mỗi chấm là một đơn hàng. Càng sang phải là sản phẩm càng đắt, càng lên cao là doanh thu càng lớn.',
     'Đơn doanh thu lớn đều là Bikes. Giá cao thì doanh thu cao, nhưng các chấm tỏa rộng vì còn phụ thuộc số lượng mua.'),
    ('9. Giá và số lượng mỗi đơn', chart_qty_price,
     'So sánh số lượng trung bình mỗi đơn (trái) và giá trung bình (phải) giữa các nhóm sản phẩm.',
     'Xe đạp: 1,4 chiếc mỗi đơn nhưng giá khoảng 1.900. Phụ kiện và quần áo: 15 chiếc mỗi đơn nhưng giá rẻ. Vì vậy Order_Quantity đứng một mình lại tương quan âm với Revenue.'),
]


# ---------------------------------------------------------------------
# 4. ĐIỀU HƯỚNG
# ---------------------------------------------------------------------
st.sidebar.title('🚲 Demo Streamlit')
page = st.sidebar.radio('Chọn bước demo', ['1. Đặt vấn đề', '2. Xử lý dữ liệu',
                                           '3. Show biểu đồ', '4. Kết quả mô hình'])
st.sidebar.caption('Thứ tự demo: Đặt vấn đề → Xử lý dữ liệu → Show biểu đồ → Kết quả mô hình')


# =====================================================================
# TRANG 1: ĐẶT VẤN ĐỀ
# =====================================================================
if page == '1. Đặt vấn đề':
    st.title('🚲 Phân tích dữ liệu bán xe đạp toàn cầu 2013 – 2023')
    st.markdown('Mỗi dòng trong bộ dữ liệu là **một đơn hàng**. Cửa hàng cần biết *bán gì, bán ở đâu, bán lúc nào* '
                'để có lời, và cần ước tính nhanh doanh thu khi báo giá cho khách.')

    a, b = st.columns(2)
    a.info('**Câu hỏi thống kê**\n\nBiến nào thật sự liên quan đến `Revenue`? '
           'Nhóm sản phẩm, quốc gia, thời gian nào mang lại nhiều doanh thu và lợi nhuận nhất?')
    b.success('**Câu hỏi dự đoán (Linear Regression)**\n\nDự đoán `Revenue` của một đơn hàng từ '
              '`Unit_Price` và `Order_Quantity` chính xác đến đâu?')

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Số đơn hàng (sau làm sạch)', f"{len(df):,}")
    c2.metric('Tổng doanh thu', f"{df['Revenue'].sum() / 1e6:,.1f} triệu")
    c3.metric('Tổng lợi nhuận', f"{df['Profit'].sum() / 1e6:,.1f} triệu")
    c4.metric('Tỷ suất lợi nhuận', f"{df['Profit'].sum() / df['Revenue'].sum() * 100:.1f}%")

    st.markdown('### Quy trình phân tích')
    st.markdown('**Chọn dữ liệu** → **Xử lý dữ liệu** (thiếu, trùng, outliers) → '
                '**Trực quan hóa** bằng biểu đồ → **Mô hình** hồi quy tuyến tính')
    st.caption('Dùng thanh bên trái để chuyển giữa các bước.')

# =====================================================================
# TRANG 2: XỬ LÝ DỮ LIỆU
# =====================================================================
elif page == '2. Xử lý dữ liệu':
    st.title('🧹 Xử lý dữ liệu: thiếu, trùng, outliers')

    left, mid, right = st.columns(3)
    with left:
        st.subheader('1. Thiếu')
        st.metric('Ô rỗng ở cột Insurance', f"{info['missing_insurance']:,}")
        st.write("Thực ra là chữ **'None'** (không mua bảo hiểm) bị pandas hiểu nhầm là rỗng "
                 "→ điền lại `'None'`, không xóa dòng nào.")
    with mid:
        st.subheader('2. Trùng')
        st.metric('Dòng trùng lặp', f"{info['duplicated']:,}")
        st.write('Dữ liệu bị **nhân đôi** (cả 33 cột giống nhau). Nếu không xóa, mọi tổng doanh thu '
                 'và lợi nhuận bị tính **gấp đôi**.')
    with right:
        st.subheader('3. Outliers')
        st.metric('Dòng sai quốc gia (đã xóa)', f"{info['wrong_country']:,}")
        st.write(f"Quốc gia chỉ có 1 dòng và không khớp bang. "
                 f"Còn **{info['outliers']:,}** đơn doanh thu lớn (> {info['upper']:,.0f}), "
                 f"trong đó **{info['outliers_bikes']:,}** là Bikes → số liệu thật, **giữ lại**.")

    st.markdown('**Ví dụ dòng sai quốc gia** (nước Áo nhưng bang lại là của Mỹ):')
    st.dataframe(info['wrong_example'], hide_index=True)

    st.markdown('### Từ dữ liệu gốc đến dữ liệu sạch')
    funnel = pd.DataFrame({
        'Bước': ['Dữ liệu gốc', 'Xóa dòng trùng', 'Xóa dòng sai quốc gia', 'Dữ liệu sạch'],
        'Số dòng': [info['rows_raw'], info['rows_raw'] - info['duplicated'],
                    info['rows_clean'], info['rows_clean']],
    })
    st.table(funnel)

    st.markdown('### Outliers: doanh thu mỗi đơn theo nhóm sản phẩm (thang log)')
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(data=df, x='Product_Category', y='Revenue', ax=ax)
    ax.set_yscale('log')
    ax.set_xlabel('')
    st.pyplot(fig)
    st.caption(f"📖 Các chấm phía trên hộp là đơn doanh thu lớn, hầu hết là Bikes vì giá cao. "
               f"Có {info['negative_profit']} đơn lỗ rất nhỏ cũng được giữ lại vì là số liệu thật.")

# =====================================================================
# TRANG 3: SHOW BIỂU ĐỒ
# =====================================================================
elif page == '3. Show biểu đồ':
    st.title('📊 Show biểu đồ')
    names = [c[0] for c in CHARTS]
    chosen = st.selectbox('Chọn biểu đồ để trình bày', names)
    title, draw, how_to_read, meaning = CHARTS[names.index(chosen)]

    st.pyplot(draw(df))
    st.info(f'📖 **Cách đọc:** {how_to_read}')
    st.success(f'💡 **Ý nghĩa:** {meaning}')

# =====================================================================
# TRANG 4: KẾT QUẢ MÔ HÌNH
# =====================================================================
else:
    st.title('🤖 Kết quả mô hình hồi quy tuyến tính')
    st.markdown(f'Dự đoán `Revenue`. Chia dữ liệu **train {sizes[0]:,} dòng (80%)** và **test {sizes[1]:,} dòng (20%)**.')
    st.markdown('- **Mô hình 1:** dùng `Order_Quantity` + `Unit_Price`  \n'
                '- **Mô hình 2:** dùng `Gross_Sales` = `Unit_Price` × `Order_Quantity`')

    left, right = st.columns(2)
    with left:
        st.markdown('**Bảng đánh giá** (R² gần 1 là tốt; MAE, RMSE càng nhỏ càng tốt)')
        st.dataframe(results.round(3))
        fig, ax = plt.subplots(figsize=(6, 4))
        results['R2 test'].plot(kind='bar', color=['lightcoral', 'seagreen'], ax=ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel('R² (test)')
        ax.tick_params(axis='x', rotation=0, labelsize=8)
        st.pyplot(fig)
    with right:
        st.markdown('**Thực tế vs Dự đoán** (mô hình 2, tập test): chấm càng gần đường đỏ càng đúng')
        fig, ax = plt.subplots(figsize=(6, 5.2))
        ax.scatter(y_test, pred2, s=6, alpha=0.3)
        ax.plot([0, y_test.max()], [0, y_test.max()], 'r--')
        ax.set_xlabel('Revenue thực tế')
        ax.set_ylabel('Revenue dự đoán')
        st.pyplot(fig)

    st.success(f'💡 Mô hình 2: **Revenue ≈ {model2.coef_[0]:.3f} × Gross_Sales + {model2.intercept_:.2f}**. '
               'Mỗi 1 đơn vị tiền theo giá niêm yết thu về khoảng 0.89 doanh thu thực.')
    st.markdown('**Vì sao mô hình 1 chỉ khoảng 0.62?** Doanh thu là *tích* (giá × số lượng), còn hồi quy tuyến tính '
                'chỉ *cộng* các biến. Khi tự tạo cột `Gross_Sales`, R² tăng lên khoảng 0.99.')

    st.markdown('### Phân bố sai số (thực tế − dự đoán) của mô hình 2')
    residual = y_test - pred2
    fig, ax = plt.subplots(figsize=(10, 3.8))
    sns.histplot(residual[residual.between(-1000, 1000)], bins=60, ax=ax)
    ax.set_xlabel('Sai số')
    st.pyplot(fig)
    st.caption('📖 Phần lớn sai số tập trung sát 0 (chỉ vẽ trong khoảng −1000 đến 1000 cho dễ nhìn).')

    st.divider()
    st.subheader('🔮 Thử dự đoán doanh thu một đơn hàng')
    a, b = st.columns(2)
    unit_price = a.number_input('Unit_Price (giá mỗi sản phẩm)', min_value=1, max_value=4000, value=2000)
    order_quantity = b.number_input('Order_Quantity (số lượng)', min_value=1, max_value=32, value=2)

    gross = unit_price * order_quantity
    pred_m1 = model1.predict(pd.DataFrame({'Order_Quantity': [order_quantity], 'Unit_Price': [unit_price]}))[0]
    pred_m2 = model2.predict(pd.DataFrame({'Gross_Sales': [gross]}))[0]

    m1, m2, m3 = st.columns(3)
    m1.metric('Gross_Sales (giá × số lượng)', f'{gross:,.0f}')
    m2.metric('Dự đoán – Mô hình 2', f'{pred_m2:,.0f}')
    m3.metric('Dự đoán – Mô hình 1', f'{pred_m1:,.0f}')

    st.warning('⚠️ Hạn chế: `Gross_Sales` gần như là "cách tính" của `Revenue` nên R² cao là dễ hiểu. '
               'Cột `Discount` không giải thích được phần chênh giữa `Gross_Sales` và `Revenue` (r ≈ 0). '
               'Mô hình dùng để ước tính nhanh khi báo giá, không phải khám phá điều mới.')
