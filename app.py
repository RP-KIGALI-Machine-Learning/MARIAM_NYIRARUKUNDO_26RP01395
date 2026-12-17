from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

st.set_page_config(page_title='Rwanda ML Segmentation', page_icon='📊', layout='wide')
BASE = Path(__file__).resolve().parent
CUSTOMER = ['Age','MonthlyIncome_RWF','VisitsPerMonth','AvgBasket_RWF','MoMoPayment_Percent','Distance_km','Membership_Months']
FARM = ['FarmSize_Hectares','CoffeeTrees_Count','Fertilizer_kg_PerYear','CherryYield_kg_PerYear','DistanceToWashingStation_km','AgronomyTraining_Sessions']

@st.cache_data
def analyze(customer):
    raw = pd.read_csv(BASE / ('isoko_customers.csv' if customer else 'rwanda_coffee_farms.csv'))
    features = CUSTOMER if customer else FARM
    clean = raw.drop_duplicates(subset=['CustomerID']).reset_index(drop=True).copy() if customer else raw.copy()
    if customer:
        for col in ['Age','MonthlyIncome_RWF','Distance_km']:
            clean[col] = clean[col].fillna(clean[col].median())
    scaler = StandardScaler().fit(clean[features]); x = scaler.transform(clean[features])
    k = 4 if customer else 3
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(x)
    clean['Cluster'] = model.labels_
    scores = []
    for n in range(2,9 if customer else 7):
        m = KMeans(n_clusters=n, random_state=42, n_init=10).fit(x)
        scores.append((n,m.inertia_,silhouette_score(x,m.labels_)))
    pca = PCA().fit(x)
    coords = pca.transform(x)
    return raw,clean,features,scaler,x,model,pca,coords,pd.DataFrame(scores,columns=['k','Inertia','Silhouette']).set_index('k')

st.sidebar.title('ML PROJECT | RWANDA')
page = st.sidebar.radio('Choose a project',['Q1 · Isoko customers','Q2 · Coffee farmers'])
customer = page.startswith('Q1')
raw,clean,features,scaler,x,model,pca,coords,scores = analyze(customer)
st.title('Isoko Customer Segmentation' if customer else 'Rwanda Coffee Farmer Segmentation')
st.caption('Unsupervised learning • K-Means • Principal component analysis • Simulated educational data')
st.write('Group shoppers for targeted promotions.' if customer else 'Group farms to tailor cooperative training, input support and collection logistics.')
a,b,c,d = st.columns(4)
a.metric('Original records',len(raw)); b.metric('Prepared records',len(clean)); c.metric('Clusters',model.n_clusters); d.metric('PCA variance (2 PCs)',f'{pca.explained_variance_ratio_[:2].sum():.2%}')
profiles = clean.groupby('Cluster')[features].mean()
if customer:
    names = {int(profiles['Age'].idxmin()):'Young Digital Budget Shoppers',int(profiles['MonthlyIncome_RWF'].idxmax()):'Affluent Bulk Buyers',int(profiles['VisitsPerMonth'].idxmax()):'Loyal Neighborhood Regulars'}
    actions = {'Young Digital Budget Shoppers':'MoMo cashback and student combo deals.','Affluent Bulk Buyers':'Weekend bulk discounts and delivery perks.','Loyal Neighborhood Regulars':'Fresh-produce morning stamp cards.','Steady Mid-Tier Shoppers':'Basket-size bonus points.'}
    for n in profiles.index: names.setdefault(int(n),'Steady Mid-Tier Shoppers')
else:
    ordered = profiles['FarmSize_Hectares'].sort_values().index
    names = dict(zip(ordered,['Remote Smallholder Subsistence Farmers','Emerging Cooperative Growers','Commercial High-Output Farms']))
    actions = {'Remote Smallholder Subsistence Farmers':'Mobile cherry collection, fertilizer micro-grants and pruning training.','Emerging Cooperative Growers':'Seasonal input credit and soil-fertility workshops.','Commercial High-Output Farms':'Traceability programs, quality bonuses and dedicated drop-off slots.'}

tabs = st.tabs(['Data preparation','Model evaluation','Clusters & PCA','Predict segment','Recommendations'])
with tabs[0]:
    st.subheader('Original dataset'); st.dataframe(raw)
    st.write(f'Exact duplicate rows: {raw.duplicated().sum()}')
    st.dataframe(pd.DataFrame({'Data type':raw.dtypes.astype(str),'Missing before':raw.isna().sum(),'Missing after':clean[raw.columns].isna().sum()}))
    st.write('Duplicate customer IDs removed; median imputation for age, income and distance.' if customer else 'No cleaning changes required for the supplied farm dataset.')
    st.subheader('Summary statistics'); st.dataframe(raw.describe(include='all'))
    col=st.selectbox('Feature distribution',features); fig,ax=plt.subplots(); ax.hist(raw[col].dropna(),bins=20,color='#187c78'); ax.set_xlabel(col); ax.set_ylabel('Count'); st.pyplot(fig); plt.close(fig)
with tabs[1]:
    st.subheader('Elbow method and silhouette scores'); st.dataframe(scores.round(4))
    a,b=st.columns(2); a.line_chart(scores['Inertia']); b.line_chart(scores['Silhouette'])
    st.write(f'Notebook final choice: k = {model.n_clusters}. Highest silhouette in tested range: k = {scores.Silhouette.idxmax()}.')
    if customer:
        hc=AgglomerativeClustering(n_clusters=4,linkage='ward').fit_predict(x)
        st.write(f'Hierarchical comparison: ARI = {adjusted_rand_score(model.labels_,hc):.4f}; NMI = {normalized_mutual_info_score(model.labels_,hc):.4f}')
        fig,ax=plt.subplots(figsize=(11,4)); dendrogram(linkage(x,method='ward'),truncate_mode='lastp',p=30,ax=ax); ax.set_title('Ward linkage dendrogram'); st.pyplot(fig); plt.close(fig)
with tabs[2]:
    st.subheader('Cluster sizes and average profiles')
    counts=clean.Cluster.value_counts().sort_index(); st.bar_chart(counts)
    st.dataframe(profiles.assign(Count=counts,Segment=pd.Series(names)).round(2))
    fig,ax=plt.subplots(figsize=(8,5))
    for n in profiles.index:
        mask=clean.Cluster==n; ax.scatter(coords[mask,0],coords[mask,1],label=f'Cluster {n}',alpha=.8)
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.legend(); st.pyplot(fig); plt.close(fig)
    st.dataframe(pd.DataFrame({'Explained variance':pca.explained_variance_ratio_,'Cumulative':np.cumsum(pca.explained_variance_ratio_)},index=[f'PC{i+1}' for i in range(len(features))]))
    st.dataframe(pd.DataFrame(pca.components_[:2].T,index=features,columns=['PC1 loading','PC2 loading']).round(4))
    st.download_button('Download clustered CSV',clean.assign(Segment=clean.Cluster.map(names)).to_csv(index=False),'clusters.csv','text/csv')
with tabs[3]:
    st.subheader('Assign a new record to an existing K-Means cluster')
    st.write('Enter feature values in their original units. Defaults are dataset medians.')
    with st.form('predict'):
        vals={f:st.number_input(f,min_value=0.0,value=float(clean[f].median()),key=f) for f in features}
        submitted=st.form_submit_button('Predict segment')
    if submitted:
        if customer and vals['MoMoPayment_Percent']>100: st.error('Mobile money percentage cannot exceed 100.')
        else:
            n=int(model.predict(scaler.transform(pd.DataFrame([vals],columns=features)))[0]); st.success(f'Cluster {n} — {names[n]}'); st.write(actions[names[n]])
    st.caption('Cluster assignment is not a supervised prediction or a guarantee of future outcomes.')
with tabs[4]:
    for n in profiles.index:
        st.markdown(f'**Cluster {n} — {names[n]}** ({counts[n] if "counts" in locals() else (clean.Cluster==n).sum()} records)'); st.write(actions[names[n]])
    st.info('Simulated, single-period educational data. Validate segments before real-world use.' + (' No product-category details are available.' if customer else ''))
