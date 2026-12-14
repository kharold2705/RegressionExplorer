# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 13:11:41 2026

@author: kharo
"""

#Start by importing the packages that we will use.
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def shared_split(data, seed=1, strata=None):
    from sklearn.model_selection import train_test_split
    labels = data[strata].astype(str) if strata else None
    dev, test = train_test_split(data.index, test_size=.2, random_state=seed, stratify=labels)
    train, val = train_test_split(dev, test_size=.25, random_state=seed, stratify=labels.loc[dev] if strata else None)
    return train, val, test


def exam_targets(data):
    for pair in [('SalePrice_USD', 'UnderContract30'), ('DailyRides', 'HighDemand')]:
        if all(c in data for c in pair):
            return pair
    return ()


def exam_data(data):
    targets = exam_targets(data)
    if not targets:
        return False
    if data.isna().any().any() or data.select_dtypes(include=np.number).isin([np.inf,-np.inf]).any().any():
        st.error('Exam mode requires complete finite data to preserve identical rows.')
        st.stop()
    if targets == ('DailyRides', 'HighDemand') and not data.HighDemand.astype(str).eq(np.where(data.DailyRides>=350,'Yes','No')).all():
        st.error('HighDemand must match DailyRides >= 350 (Yes/No).')
        st.stop()
    return True


def explore_exam():
    st.title('Explore training data')
    file=st.file_uploader('Choose a CSV file',type='csv',key='exam_eda')
    if file is None: return
    data=pd.read_csv(file)
    numeric=data.select_dtypes(include=np.number).columns.tolist()
    binary=[c for c in data if data[c].nunique()==2]
    if not numeric or not binary:
        st.error('A numeric and a binary response are required.'); return
    targets=exam_targets(data)
    response=st.selectbox('Quantitative response',numeric,index=numeric.index(targets[0]) if targets else 0)
    options=[c for c in binary if c!=response]
    if not options: return
    category=st.selectbox('Categorical response',options,index=options.index(targets[1]) if targets else 0)
    if exam_data(data):
        strata=targets[1]
    else:
        strata=category
    seed=st.number_input('Random state',min_value=0,value=1,step=1,disabled=bool(targets))
    tr,va,te=shared_split(data,int(seed),strata)
    train=data.loc[tr]
    st.write(f'Stratified by {strata}; random state {seed}; test first (20%), then validation (25% of remaining rows).')
    st.write('Training / validation / test:',len(tr),len(va),len(te))
    st.dataframe(pd.DataFrame({'Count':train[category].value_counts(),'Proportion':train[category].value_counts(normalize=True)}))
    st.dataframe(train[response].describe())
    st.dataframe(train.describe(include='all').T)
    st.dataframe(train.isna().sum())
    numeric=[c for c in numeric if c not in {response,category,*targets}]
    pool=st.multiselect('Quantitative predictors for correlations',numeric,default=numeric)
    fig,ax=plt.subplots(); ax.hist(train[response],bins=20,edgecolor='black'); ax.set(xlabel=response,ylabel='Count'); st.pyplot(fig); plt.close(fig)
    if numeric:
        for j in range(2):
            x=st.selectbox(f'Predictor for {response} scatterplot',numeric,index=min(j,len(numeric)-1),key=f'eda{j}')
            fig,ax=plt.subplots(); ax.scatter(train[x],train[response],alpha=.5); ax.set(xlabel=x,ylabel=response); st.pyplot(fig); plt.close(fig)
    if len(numeric)>=2:
        a=st.selectbox('Class scatterplot x',numeric); b=st.selectbox('Class scatterplot y',[c for c in numeric if c!=a])
        fig,ax=plt.subplots()
        for label,g in train.groupby(category): ax.scatter(g[a],g[b],alpha=.5,label=label)
        ax.set(xlabel=a,ylabel=b); ax.legend(); st.pyplot(fig); plt.close(fig)
    if pool:
        cols=pool+[response]
        corr=train[cols].corr(); st.dataframe(corr)
        fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(cols)),cols,rotation=90); ax.set_yticks(range(len(cols)),cols); fig.colorbar(im); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.download_button('Download split row assignments',pd.DataFrame({'Row':list(tr)+list(va)+list(te),'Split':['Training']*len(tr)+['Validation']*len(va)+['Test']*len(te)}).sort_values('Row').to_csv(index=False),'split.csv')


def feature_selection():
    from itertools import combinations
    from math import comb
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import Ridge, Lasso
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_absolute_error
    st.title('Feature Selection and Regularization')
    file = st.file_uploader('Choose a CSV file', type='csv', key='feature_file')
    if file is None:
        return
    data = pd.read_csv(file)
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    if not numeric:
        st.error('A numeric response is required.')
        return
    response = st.selectbox('Response variable', numeric, index=numeric.index(exam_targets(data)[0]) if exam_targets(data) else numeric.index('Salary') if 'Salary' in numeric else 0)
    exam = exam_data(data)
    candidates = [c for c in data if c != response and (not exam or c not in exam_targets(data))]
    predictors = st.multiselect('Candidate predictors', candidates, default=[c for c in candidates if c != 'ListingDate'])
    seed = st.number_input('Random state', min_value=0, value=1 if exam else 6, step=1, disabled=exam)
    if not predictors:
        return
    clean = data[[response]+predictors].replace([np.inf,-np.inf],np.nan).dropna()
    st.write('Missing responses:', int(data[response].isna().sum()), 'Complete rows:', len(clean))
    if len(clean) < 15:
        st.error('At least 15 complete rows are required.')
        return
    tr,va,te=shared_split(data if exam else clean,int(seed),exam_targets(data)[1] if exam else None)
    Xtr,Xval,Xtest=[clean.loc[idx,predictors] for idx in (tr,va,te)]
    ytr,yval,ytest=[clean.loc[idx,response] for idx in (tr,va,te)]
    cats = Xtr.select_dtypes(exclude=np.number).columns.tolist()
    if cats:
        encoder = OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False)
        encoder.fit(Xtr[cats])
        names = encoder.get_feature_names_out(cats)
        def encode(frame):
            out = frame.drop(columns=cats).copy()
            encoded = pd.DataFrame(encoder.transform(frame[cats]),index=frame.index,columns=names)
            for c in cats:
                for name in names:
                    if name.startswith(c+'_'):
                        out[name] = encoded[name]
            order = [n for c in predictors for n in ([c] if c not in cats else [n for n in names if n.startswith(c+'_')])]
            return out[order]
        Xtr,Xval,Xtest = map(encode,(Xtr,Xval,Xtest))
    cols = list(Xtr.columns)
    p = len(cols)
    if not p or p >= len(Xtr) or p > 60:
        st.error('Select fewer predictors: full OLS and backward selection require fewer encoded predictors than training rows; this workflow also caps predictors at 60.')
        return
    st.write('Train / validation / test:', len(Xtr),len(Xval),len(Xtest))
    st.write('Encoded predictors:',cols)
    subset_pool=st.multiselect('Best subset predictor pool (maximum 8)',cols,default=cols[:8],max_selections=8)
    if not subset_pool: return
    cap=len(subset_pool)
    while cap > 0 and sum(comb(len(subset_pool),k) for k in range(1,cap+1)) > 170000:
        cap -= 1
    st.write('Effective exhaustive size cap:',cap,'Candidate subsets:',sum(comb(len(subset_pool),k) for k in range(1,cap+1)))
    max_components = st.number_input('Maximum components',1,min(p,len(Xtr)-1),min(p,len(Xtr)-1))
    rlo,rhi = st.slider('Ridge log10 alpha range',-6.0,6.0,(-3.0,4.0),.1)
    llo,lhi = st.slider('Lasso log10 alpha range',-6.0,6.0,(-2.0,2.7),.1)
    grid = st.number_input('Penalty grid points',2,100,36)
    poly_cols=st.multiselect('Optional predictors to expand with polynomial terms',cols,default=[])
    poly_degree=st.slider('Polynomial degree',2,3,2)
    if not st.checkbox('Run feature selection (keep checked to inspect results)'):
        return
    results=[]
    def record(name,setting,mse,model,features):
        results.append((name,setting,mse,model,features))
    def fit_subset(features):
        model=LinearRegression().fit(Xtr[list(features)],ytr)
        rss=np.sum((ytr-model.predict(Xtr[list(features)]))**2)
        mse=mean_squared_error(yval,model.predict(Xval[list(features)]))
        return rss,mse,model,list(features)
    record('Mean-only',0,mean_squared_error(yval,np.full(len(yval),ytr.mean())),None,[])
    full=fit_subset(cols)
    record('Full OLS',p,full[1],full[2],cols)
    if poly_cols:
        other=[c for c in cols if c not in poly_cols]
        transform=ColumnTransformer([('poly',PolynomialFeatures(degree=poly_degree,include_bias=False),poly_cols),('other','passthrough',other)])
        model=make_pipeline(transform,LinearRegression()).fit(Xtr,ytr)
        record('Polynomial',poly_degree,mean_squared_error(yval,model.predict(Xval)),model,cols)
    paths={}
    with st.spinner('Searching subsets and fitting models...'):
        for method in ['Best subset','Forward','Backward']:
            path=[]
            selected=[] if method!='Backward' else cols.copy()
            if method=='Backward':
                path.append(full)
            sizes=range(1,cap+1) if method=='Best subset' else range(1,p+1) if method=='Forward' else range(p-1,0,-1)
            for k in sizes:
                if method=='Best subset':
                    options=combinations(subset_pool,k)
                elif method=='Forward':
                    options=(selected+[c] for c in cols if c not in selected)
                else:
                    options=([c for c in selected if c!=drop] for drop in selected)
                best=min((fit_subset(f) for f in options),key=lambda a:a[0])
                selected=best[3]
                path.append(best)
            if path:
                best=min(path,key=lambda a:a[1])
                record(method,len(best[3]),best[1],best[2],best[3])
                paths[method]=sorted(path,key=lambda a:len(a[3]))
        fig,ax=plt.subplots()
        for method,path in paths.items():
            ax.plot([len(a[3]) for a in path],[np.sqrt(a[1]) for a in path],marker='o',label=method)
            st.write(method,'selected predictors:',min(path,key=lambda a:a[1])[3])
        ax.set(xlabel='Number of predictors',ylabel='Validation RMSE'); ax.legend(); st.pyplot(fig); plt.close(fig)
        fig,ax=plt.subplots()
        for method,path in paths.items():
            ax.plot([len(a[3]) for a in path],[a[0] for a in path],marker='o',label=method)
            st.dataframe(pd.DataFrame([(len(a[3]),a[0],np.sqrt(a[1]),', '.join(a[3])) for a in path],columns=['Size','Training RSS','Validation RMSE','Predictors']))
        ax.set(xlabel='Number of predictors',ylabel='Training RSS'); ax.legend(); st.pyplot(fig); plt.close(fig)
        for name,alphas in [('Ridge',np.logspace(rlo,rhi,int(grid))),('Lasso',np.logspace(llo,lhi,int(grid)))]:
            models=[]; errors=[]; coefs=[]
            for alpha in alphas:
                estimator=Ridge(alpha=alpha) if name=='Ridge' else Lasso(alpha=alpha,max_iter=50000)
                model=make_pipeline(StandardScaler(),estimator).fit(Xtr,ytr)
                models.append(model); errors.append(mean_squared_error(yval,model.predict(Xval))); coefs.append(estimator.coef_)
            i=int(np.argmin(errors)); record(name,float(alphas[i]),errors[i],models[i],cols)
            st.subheader(name)
            st.write('Selected alpha:',alphas[i])
            if name=='Lasso':
                st.write('Retained predictors:',[c for c,b in zip(cols,coefs[i]) if b!=0]); st.write('Zero slopes:',[c for c,b in zip(cols,coefs[i]) if b==0])
            fig,ax=plt.subplots(); ax.plot(alphas,coefs); ax.set(xscale='log',xlabel='Alpha',ylabel='Standardized coefficients'); st.pyplot(fig); plt.close(fig)
            fig,ax=plt.subplots(); ax.plot(alphas,np.sqrt(errors)); ax.set(xscale='log',xlabel='Alpha',ylabel='Validation RMSE'); st.pyplot(fig); plt.close(fig)
        fig,ax=plt.subplots()
        for name in ['PCR','PLS']:
            models=[]; errors=[]
            for k in range(1,int(max_components)+1):
                model=make_pipeline(StandardScaler(),PCA(n_components=k),LinearRegression()) if name=='PCR' else make_pipeline(StandardScaler(),PLSRegression(n_components=k,scale=False))
                model.fit(Xtr,ytr); models.append(model); errors.append(mean_squared_error(yval,model.predict(Xval)))
            i=int(np.argmin(errors)); record(name,i+1,errors[i],models[i],cols)
            ax.plot(range(1,int(max_components)+1),np.sqrt(errors),label=name,marker='o'); st.dataframe(pd.DataFrame({'Components':range(1,int(max_components)+1),'Validation RMSE':np.sqrt(errors)}))
            weights=models[i].named_steps['pca'].components_.T if name=='PCR' else models[i].named_steps['plsregression'].x_weights_
            st.write(name,'selected components:',i+1,'Component weights:')
            st.dataframe(pd.DataFrame(weights,index=cols,columns=[f'Component {j+1}' for j in range(i+1)]))
        ax.set(xlabel='Components',ylabel='Validation RMSE'); ax.legend(); st.pyplot(fig); plt.close(fig)
    table=pd.DataFrame([(n,s,e,np.sqrt(e)) for n,s,e,m,f in results],columns=['Method','Setting','Validation MSE','Validation RMSE']).sort_values('Validation MSE')
    st.dataframe(table)
    fitted=[a for a in results if a[3] is not None]
    choice=st.selectbox('Final fitted regression model',[a[0] for a in fitted],index=int(np.argmin([a[2] for a in fitted])))
    name,setting,error,model,features=next(a for a in fitted if a[0]==choice)
    if not st.button('Freeze and evaluate regression on test set'): return
    pred=np.full(len(ytest),ytr.mean()) if model is None else np.asarray(model.predict(Xtest[features])).ravel()
    st.success(f'Selected model: {name}')
    st.dataframe(pd.DataFrame({'CSV row index':ytest.index,'Observed':ytest.to_numpy(),'Predicted':pred}))
    st.write('Test RMSE:',np.sqrt(mean_squared_error(ytest,pred)),'Test MAE:',mean_absolute_error(ytest,pred),'Test R²:',r2_score(ytest,pred))
    fig,ax=plt.subplots(); ax.scatter(ytest,pred); lo=min(ytest.min(),pred.min()); hi=max(ytest.max(),pred.max()); ax.plot([lo,hi],[lo,hi],'--'); ax.set(xlabel='Observed',ylabel='Predicted'); st.pyplot(fig); plt.close(fig)


def regularized_classification():
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score,confusion_matrix
    st.title('Logistic Regression: L2 Regularization')
    file=st.file_uploader('Choose a CSV file',type='csv',key='regularized_file')
    if file is None:
        return
    data=pd.read_csv(file)
    responses=[c for c in data if data[c].nunique()==2]
    if not responses:
        st.warning('A binary response is required.'); return
    response=st.selectbox('Response',responses,index=responses.index('default') if 'default' in responses else 0)
    positive=st.selectbox('Positive class',sorted(data[response].dropna().astype(str).unique()),index=1)
    numeric=[c for c in data.select_dtypes(include=np.number) if c!=response and c not in exam_targets(data)]
    predictors=st.multiselect('Predictors',numeric,default=[c for c in numeric if c.lower() in ['balance','income']])
    seed=st.number_input('Random state',min_value=0,value=7,step=1)
    threshold=st.slider('Decision threshold',0.,1.,.5,.01)
    C=st.number_input('L2 C (inverse penalty strength)',min_value=.000001,value=1.)
    if not predictors:
        return
    clean=data[[response]+predictors].replace([np.inf,-np.inf],np.nan).dropna()
    X=clean[predictors]; y=(clean[response].astype(str)==positive).astype(int)
    try:
        Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,random_state=int(seed),stratify=y)
        Xtr,Xval,ytr,yval=train_test_split(Xdev,ydev,test_size=.25,random_state=int(seed),stratify=ydev)
        st.write('Train / validation / test:',len(Xtr),len(Xval),len(Xtest))
        rows=[]
        for name,est in [('Logistic baseline',LogisticRegression(penalty=None,max_iter=5000)),('L2 logistic',LogisticRegression(C=C,max_iter=5000))]:
            model=make_pipeline(StandardScaler(),est).fit(Xtr,ytr)
            prob=model.predict_proba(Xval)[:,1]
            rows.append([name,roc_auc_score(yval,prob)])
            st.write(name,'validation confusion matrix (threshold',threshold,')')
            st.dataframe(pd.DataFrame(confusion_matrix(yval,prob>=threshold,labels=[0,1]),index=['Actual negative','Actual positive'],columns=['Predicted negative','Predicted positive']))
        st.dataframe(pd.DataFrame(rows,columns=['Method','Validation ROC AUC']))
        st.write('L2 penalizes large coefficients. Scaling and fitting use training data only; test data remain held out.')
    except ValueError as e:
        st.error(str(e))


def tree_workflow():
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve, log_loss, mean_absolute_error
    st.title('Tree-based algorithms')
    file = st.file_uploader('Choose a CSV file', type='csv', key='tree_file')
    if file is None:
        return
    data = pd.read_csv(file)
    if 'Sales' in data and 'High' not in data:
        data['High'] = np.where(data.Sales > 8, 'Yes', 'No')
    targets = exam_targets(data) or (('Sales','High') if {'Sales','High'}.issubset(data.columns) else ())
    classification = st.radio('Prediction task', ['Regression','Classification'], key='tree_task') == 'Classification'
    numeric = list(data.select_dtypes(include=np.number).columns)
    choices = [c for c in data if data[c].nunique()==2] if classification else numeric
    if not choices:
        st.warning('No suitable response columns.'); return
    default = targets[int(classification)] if targets else choices[0]
    response = st.selectbox('Response', choices, index=choices.index(default) if default in choices else 0, key='tree_response')
    excluded = set(targets) | {response}
    available = [c for c in data if c not in excluded]
    predictors = st.multiselect('Predictors', available, default=available, key='tree_predictors')
    if targets: st.caption('Both linked response columns are excluded to prevent leakage.')
    if not predictors: return
    strata = st.selectbox('Stratify split by', [None]+[c for c in data if data[c].nunique()==2], index=([None]+[c for c in data if data[c].nunique()==2]).index(targets[1]) if targets else 0, key='tree_strata')
    if classification and strata is None: strata=response
    seed = int(st.number_input('Random state', min_value=0, value=8 if targets==('Sales','High') else 1, key='tree_seed'))
    cols = list(dict.fromkeys(predictors+[response]+([strata] if strata else [])))
    data = data.dropna(subset=cols).reset_index(drop=True)
    if data[predictors].select_dtypes(include=np.number).isin([np.inf,-np.inf]).any().any():
        st.error('Predictors must be finite.'); return
    y = data[response].astype(str) if classification else data[response]
    positive = st.selectbox('Positive class', sorted(y.unique()), index=1, key='tree_positive') if classification else None
    depth = int(st.number_input('Shallow tree depth',1,20,2,key='tree_depth'))
    criterion = st.selectbox('Classification impurity',['gini','entropy'],key='tree_criterion') if classification else 'squared_error'
    B = int(st.number_input('Forest trees',10,1000,300,key='tree_B'))
    boost_depth = int(st.number_input('Boosting depth',1,10,2,key='tree_bd'))
    boost_B = int(st.number_input('Maximum boosting stages',10,1000,200 if classification else 500,key='tree_bb'))
    rate = float(st.number_input('Boosting learning rate',.001,1.,.05 if classification else .10,key='tree_rate'))
    try:
        tr, va, te = shared_split(data,seed,strata)
    except ValueError as e:
        st.error(str(e)); return
    raw = data[predictors]
    Xtr = pd.get_dummies(raw.loc[tr],dtype=int)
    Xva = pd.get_dummies(raw.loc[va],dtype=int).reindex(columns=Xtr.columns,fill_value=0)
    Xte = pd.get_dummies(raw.loc[te],dtype=int).reindex(columns=Xtr.columns,fill_value=0)
    yt,yv,ys = y.loc[tr],y.loc[va],y.loc[te]
    p = Xtr.shape[1]
    m = int(st.number_input('Forest candidate predictors per split (m)',1,p,max(1,int(np.sqrt(p))),key='tree_m'))
    st.write('Training / validation / test:',len(tr),len(va),len(te),'| Encoded predictors:',p)
    st.caption('Unseen categorical levels are encoded as all zeros for that variable. No standardization is needed.')
    @st.cache_data(show_spinner='Fitting tree models…')
    def fit_models(Xtr,Xva,yt,yv,classification,seed,depth,criterion,B,m,boost_depth,boost_B,rate):
        Tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
        Forest = RandomForestClassifier if classification else RandomForestRegressor
        Boost = GradientBoostingClassifier if classification else GradientBoostingRegressor
        loss = (lambda a,b: 1-accuracy_score(a,b)) if classification else mean_squared_error
        small = Tree(max_depth=depth,criterion=criterion,random_state=seed).fit(Xtr,yt)
        large = Tree(criterion=criterion,random_state=seed).fit(Xtr,yt)
        rows=[]; candidates=[]
        for a in np.unique(np.maximum(0,large.cost_complexity_pruning_path(Xtr,yt).ccp_alphas)):
            model=Tree(criterion=criterion,ccp_alpha=a,random_state=seed).fit(Xtr,yt)
            candidates.append(model); rows.append((a,model.get_n_leaves(),loss(yt,model.predict(Xtr)),loss(yv,model.predict(Xva))))
        pruning=pd.DataFrame(rows,columns=['Alpha','Leaves','Training error','Validation error'])
        best=pruning.sort_values(['Validation error','Leaves','Alpha']).index[0]
        models={'Shallow tree':small,'Pruned tree':candidates[best]}
        rfrows=[]; forests={}
        for k in sorted(set([m,min(3,Xtr.shape[1]),min(6,Xtr.shape[1]),Xtr.shape[1]])):
            f=Forest(n_estimators=B,max_features=k,bootstrap=True,oob_score=True,random_state=seed,n_jobs=-1).fit(Xtr,yt)
            forests[k]=f
            oob=1-f.oob_score_ if classification else mean_squared_error(yt,f.oob_prediction_)
            rfrows.append((k,oob,loss(yv,f.predict(Xva))))
        rf=pd.DataFrame(rfrows,columns=['m','OOB error','Validation error'])
        models['Bagging']=forests[Xtr.shape[1]]
        models['Random forest']=forests[m if classification else int(rf.loc[rf['Validation error'].idxmin(),'m'])]
        curves={}; br=[]
        for r in ([rate] if classification else sorted(set([.03,rate]))):
            b=Boost(n_estimators=boost_B,learning_rate=r,max_depth=boost_depth,random_state=seed).fit(Xtr,yt)
            train=[loss(yt,z) for z in b.staged_predict(Xtr)]; val=[loss(yv,z) for z in b.staged_predict(Xva)]
            curves[r]=pd.DataFrame({'Training':train,'Validation':val},index=range(1,boost_B+1))
            n=boost_B if classification else int(np.argmin(val))+1
            br.append((r,n,val[n-1]))
        bt=pd.DataFrame(br,columns=['Learning rate','Trees','Validation error']); chosen=bt.loc[bt['Validation error'].idxmin()]
        models['Boosting']=Boost(n_estimators=int(chosen.Trees),learning_rate=float(chosen['Learning rate']),max_depth=boost_depth,random_state=seed).fit(Xtr,yt)
        return models,pruning,rf,bt,curves
    try:
        models,pruning,rf,bt,curves=fit_models(Xtr,Xva,yt,yv,classification,seed,depth,criterion,B,m,boost_depth,boost_B,rate)
    except ValueError as e:
        st.error(str(e)); return
    st.subheader('Cost-complexity pruning'); st.dataframe(pruning); st.line_chart(pruning.sort_values('Leaves').set_index('Leaves')[['Training error','Validation error']])
    st.subheader('Forest comparison'); st.dataframe(rf)
    st.subheader('Boosting validation curves'); st.dataframe(bt)
    for r,curve in curves.items():
        st.write('Learning rate:',r); st.line_chart(curve)
    def evaluate(model,X,y,t=.5):
        if not classification:
            pred=model.predict(X); mse=mean_squared_error(y,pred)
            return {'MSE':mse,'RMSE':np.sqrt(mse),'MAE':mean_absolute_error(y,pred),'R²':r2_score(y,pred)}
        prob=model.predict_proba(X)[:,list(model.classes_).index(positive)]
        neg=next(c for c in model.classes_ if c!=positive)
        pred=np.where(prob>t,positive,neg); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[neg,positive]).ravel()
        return {'Accuracy':accuracy_score(y,pred),'Sensitivity':tp/max(1,tp+fn),'Specificity':tn/max(1,tn+fp),'Precision':tp/max(1,tp+fp),'AUC':roc_auc_score(y==positive,prob),'Log loss':log_loss(y,model.predict_proba(X),labels=model.classes_),'TN':tn,'FP':fp,'FN':fn,'TP':tp}
    st.subheader('Validation model comparison')
    rows=[dict(Method=name,**({'Threshold':t} if classification else {}),**evaluate(model,Xva,yv,t)) for name,model in models.items() for t in ([.3,.5,.7] if classification else [.5])]
    table=pd.DataFrame(rows); st.dataframe(table)
    st.download_button('Download validation results',table.to_csv(index=False),'tree_validation.csv')
    if classification:
        fig,ax=plt.subplots()
        for name,model in models.items():
            prob=model.predict_proba(Xva)[:,list(model.classes_).index(positive)]; fpr,tpr,_=roc_curve(yv==positive,prob); ax.plot(fpr,tpr,label=name)
        ax.plot([0,1],[0,1],'--'); ax.set(xlabel='False-positive rate',ylabel='Sensitivity'); ax.legend(); st.pyplot(fig); plt.close(fig)
        best=table.sort_values(['AUC','Accuracy','Threshold'],ascending=[False,False,True]).iloc[0]
        st.write('Always-majority validation accuracy:',accuracy_score(yv,np.repeat(yt.mode().iloc[0],len(yv))))
    else:
        best=table.sort_values('MSE').iloc[0]; st.write('Mean-only validation RMSE:',np.sqrt(mean_squared_error(yv,np.repeat(yt.mean(),len(yv)))))
    name=st.selectbox('Inspect / select final model',list(models),index=list(models).index(best.Method),key='tree_final')
    model=models[name]
    threshold=st.slider('Positive probability threshold',0.,1.,float(best.Threshold),.01,key='tree_threshold') if classification else .5
    metrics=evaluate(model,Xva,yv,threshold); st.write(metrics)
    if classification: st.dataframe(pd.DataFrame([[metrics['TN'],metrics['FP']],[metrics['FN'],metrics['TP']]],index=['Actual negative','Actual positive'],columns=['Predicted negative','Predicted positive']))
    st.write('Model settings:',model.get_params())
    importance=pd.Series(model.feature_importances_,index=Xtr.columns).sort_values(ascending=False); st.bar_chart(importance); st.dataframe(importance.rename('Importance'))
    tree=models[st.radio('Tree to visualize',['Shallow tree','Pruned tree'],key='tree_view')]
    fig,ax=plt.subplots(figsize=(15,7)); plot_tree(tree,feature_names=list(Xtr.columns),class_names=list(tree.classes_) if classification else None,filled=True,rounded=True,max_depth=4,fontsize=8,ax=ax); st.pyplot(fig); plt.close(fig)
    st.code(export_text(tree,feature_names=list(Xtr.columns),max_depth=20))
    i=int(st.number_input('Validation observation (position)',0,len(Xva)-1,0,key='tree_obs')); obs=Xva.iloc[[i]]; leaf=tree.apply(obs)[0]; mask=tree.apply(Xtr)==leaf
    path=tree.decision_path(obs).indices; rules=[]
    for node in path:
        f=tree.tree_.feature[node]
        if f>=0:
            cut=tree.tree_.threshold[node]; v=obs.iloc[0,f]; rules.append(f'{Xtr.columns[f]} = {v:g} {"<=" if v<=cut else ">"} {cut:g}')
    st.write('Observation path:',rules,'Leaf:',int(leaf),'Training observations:',int(mask.sum()))
    st.write('Leaf class counts and probabilities:' if classification else 'Leaf training mean:',pd.DataFrame({'Count':yt[mask].value_counts(),'Probability':yt[mask].value_counts(normalize=True)}) if classification else float(yt[mask].mean()))
    st.write('Tree prediction:',tree.predict(obs)[0],'Actual:',yv.iloc[i])
    if st.button('Evaluate selected model on final test set',key='tree_test'):
        st.subheader('Final test results'); st.write(evaluate(model,Xte,ys,threshold))


#set page settings
st.set_page_config(page_title="Regression Explorer", layout="centered")
analysis_type = st.selectbox("Analysis type", ["Regression", "Classification", "Explore training data", "Tree-based algorithms"])
if analysis_type == "Tree-based algorithms":
    tree_workflow()
    st.stop()
if analysis_type == "Explore training data":
    explore_exam()
    st.stop()
if analysis_type == "Regression":
    regression_mode = st.selectbox("Regression analysis", ["Regression Explorer", "Feature Selection and Regularization"])
    if regression_mode == "Feature Selection and Regularization":
        feature_selection()
        st.stop()
    st.title("Regression Explorer")
    st.write("Upload a CSV to begin your analysis.")

    #Add a file picker button
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file is None:
        st.info("Upload a dataset.")
        st.stop()
    #reads csv file from the uploaded file
    data = pd.read_csv(file)
    targets = exam_targets(data)
    if exam_data(data):
        tr, va, te = shared_split(data, 1, targets[1])
        data = data.loc[tr].copy()
        st.info("Exam dataset: this exploratory regression page uses training rows only. Use Feature Selection and Regularization for held-out evaluation.")
    #Add subhead
    st.subheader("Data overview")
    #Display text
    st.write("Dimensions (rows, columns):", data.shape)
    #display the first 10 rows in a streamlit dataframe
    st.dataframe(data.head(10))
    st.write("Column types:")
    st.dataframe(data.dtypes.astype(str))
    st.write("Summary statistics:")
    st.dataframe(data.describe(include="all").T)
    st.write("Missing values:")
    st.dataframe(data.isna().sum())

    #List of all numeric columns
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    #Check if there are no numeric columns
    if not numeric:
        st.error("No numeric response variable found.")
        st.stop()

    #Drop down for user to select a response variable
    response = st.selectbox("Response variable", numeric, index=numeric.index(targets[0]) if targets else 0)
    #List of candidate predictors, excluding the response variable
    candidates = [c for c in data.columns if c != response and c not in targets]
    #Drop down for the user to select multiple predictors
    predictors = st.multiselect("Predictor variables", candidates)
    #Identify predictors that are not numeric
    default_cats = [c for c in predictors if c not in numeric]
    #User can select which predictors should be treated as categorical
    categorical = st.multiselect(
        "Treat selected predictors as categorical",
        predictors, default=default_cats
    )
    #Identify predictors that are not categorized as categorical
    quantitative = [c for c in predictors if c not in categorical]
    #Display quantitative and categorical predictors
    st.write("Quantitative:", quantitative)
    st.write("Categorical:", categorical)

    st.subheader("Explore the data")
    #Select plot type
    plot_type = st.radio("Plot type", ["Histogram", "Boxplot", "Scatterplot"])
    #Select variable to plot
    plot_col = st.selectbox("Numeric variable", numeric, key="plot_col")


    #User can customize the number of histogram bins
    if plot_type == "Histogram":
        bins = st.slider("Number of bins", min_value=5, max_value=50, value=20)


    fig, ax = plt.subplots()
    if plot_type == "Histogram":
        ax.hist(data[plot_col].dropna(), bins=bins, edgecolor="black")
    elif plot_type == "Boxplot":
        ax.boxplot(data[plot_col].dropna())
    else:
        ax.scatter(data[plot_col], data[response], alpha=0.5)
        ax.set_ylabel(response)
    ax.set_xlabel(plot_col)
    ax.set_title(f"{plot_type}: {plot_col}")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Linear regression")
    fit_vars = st.multiselect("Numeric model predictors", quantitative)
    if st.button("Fit regression"):
        if not fit_vars:
            st.warning("Select at least one numeric predictor.")
        else:
            clean = data[[response] + fit_vars].dropna()
            X = clean[fit_vars]
            y = clean[response]
            model = LinearRegression().fit(X, y)
            predicted = model.predict(X)
            residuals = y.to_numpy() - predicted
            n, p = X.shape
            rss = np.sum(residuals**2)
            if n <= p + 1:
                st.error("Insufficient residual degrees of freedom.")
            else:
                st.session_state["fit"] = dict(
                    model=model, X=X, y=y, predicted=predicted,
                    residuals=residuals, rss=rss,
                    rse=np.sqrt(rss/(n-p-1)),
                    r2=r2_score(y, predicted)
                )
    if "fit" in st.session_state:
        r = st.session_state["fit"]
        st.write("R-squared:", round(r["r2"], 4))
        st.write("RSS:", round(r["rss"], 2))
        st.write("RSE:", round(r["rse"], 2))
        st.write("Intercept:", r["model"].intercept_)
        st.dataframe(pd.DataFrame({
            "Predictor": r["X"].columns,
            "Coefficient": r["model"].coef_
        }))


    st.subheader("Polynomial experiment")
    if quantitative:
        poly_var = st.selectbox("Polynomial variable", quantitative)
        degree = st.slider("Degree", 1, 5, 2)
        sub = data[[response, poly_var]].dropna()
        X0 = sub[[poly_var]]
        y0 = sub[response]
        transformer = PolynomialFeatures(degree=degree, include_bias=False)
        Xp = transformer.fit_transform(X0)
        poly_model = LinearRegression().fit(Xp, y0)
        #Calculate predicted values and residuals for the polynomial model
        poly_predicted = poly_model.predict(Xp)
        poly_residuals = y0.to_numpy() - poly_predicted
        # Display the polynomial regression coefficients
        st.write("Intercept:", poly_model.intercept_)

        coefficient_table = pd.DataFrame({
            "Term": transformer.get_feature_names_out(),
            "Coefficient": poly_model.coef_
        })
    
        st.dataframe(coefficient_table)
        st.write("Training R-squared:", round(poly_model.score(Xp, y0), 4))
        st.write("Terms:", transformer.get_feature_names_out())
        grid = pd.DataFrame({
            poly_var: np.linspace(X0[poly_var].min(),
                                 X0[poly_var].max(), 200)
        })
        fig, ax = plt.subplots()
        ax.scatter(X0[poly_var], y0, alpha=0.3)
        ax.plot(grid[poly_var], poly_model.predict(
            transformer.transform(grid)), color="black")
        ax.set(xlabel=poly_var, ylabel=response, title=f"Degree {degree}")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Interaction experiment")
    if len(quantitative) >= 2:
        x1 = st.selectbox("First variable", quantitative, key="x1")
        x2 = st.selectbox("Second variable",
                          [x for x in quantitative if x != x1], key="x2")
        if st.button("Compare interaction"):
            sub = data[[response, x1, x2]].dropna().copy()
            sub[f"{x1} * {x2}"] = sub[x1] * sub[x2]
            y = sub[response]
            reduced = sub[[x1, x2]]
            full = sub[[x1, x2, f"{x1} * {x2}"]]
            m0 = LinearRegression().fit(reduced, y)
            m1 = LinearRegression().fit(full, y)
            #Save interaction model for hypothesis testing
            st.session_state["interaction_fit"] = dict(
                model=m1, X=full, y=y,
                response=response, x1=x1, x2=x2
            )
            st.write("Additive R-squared:", m0.score(reduced, y))
            st.write("Interaction R-squared:", m1.score(full, y))
            st.dataframe(pd.DataFrame({
                "Term": full.columns, "Coefficient": m1.coef_
            }))


    st.subheader("Residual diagnostics")
    #Select which model to display residuals for
    models = []
    if "fit" in st.session_state:
        models.append("Linear regression")
    if quantitative:
        models.append("Polynomial regression")
    if "interaction_fit" in st.session_state:
        models.append("Interaction regression")

    if models:
        selected_model = st.selectbox("Select model", models)
        if selected_model == "Linear regression":
            r = st.session_state["fit"]
        elif selected_model == "Polynomial regression":
            r = {
                "predicted": poly_model.predict(Xp),
                "residuals": y0.to_numpy() - poly_model.predict(Xp)
            }
        else:
            result = st.session_state["interaction_fit"]
            predicted = result["model"].predict(result["X"])
            r = {
                "predicted": predicted,
                "residuals": result["y"].to_numpy() - predicted
            }

        c1, c2 = st.columns(2)
        fig1, ax1 = plt.subplots()
        ax1.scatter(r["predicted"], r["residuals"], alpha=0.5)
        ax1.axhline(0, color="black", linestyle="--")
        ax1.set(xlabel="Fitted", ylabel="Residual",
                title="Residuals versus fitted")
        c1.pyplot(fig1)
        plt.close(fig1)
        fig2, ax2 = plt.subplots()
        ax2.hist(r["residuals"], bins=20, edgecolor="black")
        ax2.set(title="Residual distribution", xlabel="Residual")
        c2.pyplot(fig2)
        plt.close(fig2)
    
    st.subheader("Categorical encoding")
    if categorical and st.checkbox("Show dummy-variable preview"):
        raw = data[categorical].dropna().astype(str)
        enc = OneHotEncoder(drop="first", sparse_output=False)
        values = enc.fit_transform(raw)
        names = enc.get_feature_names_out(categorical)
        st.dataframe(pd.DataFrame(values, columns=names).head())
        for name, levels in zip(categorical, enc.categories_):
            st.write(f"{name}: reference category = {levels[0]}")

        
    #hypothesis testing
    st.subheader("Coefficient Hypothesis Testing")
    #Select which regression model to test
    test_model = st.selectbox(
        "Select model for hypothesis testing",
        ["Linear regression", "Polynomial regression", "Interaction regression"]
    )
    if test_model == "Linear regression" and "fit" not in st.session_state:
        st.info("Fit a quantitative regression model first.")
    elif test_model == "Polynomial regression" and not quantitative:
        st.info("Select a quantitative predictor first.")
    elif test_model == "Interaction regression" and "interaction_fit" not in st.session_state:
        st.info("Fit an interaction regression model first.")
    else:
        #Retrieve the selected regression model
        if test_model == "Linear regression":
            result = st.session_state["fit"]
            X = result["X"]
            y = result["y"]
            model = result["model"]
        elif test_model == "Polynomial regression":
            X = pd.DataFrame(
                Xp,
                columns=transformer.get_feature_names_out()
            )
            y = y0
            model = poly_model
        else:
            result = st.session_state["interaction_fit"]
            X = result["X"]
            y = result["y"]
            model = result["model"]
        # Let the user select a significance level
        alpha = st.selectbox(
            "Significance level (alpha)",
            [0.01, 0.05, 0.10],
            index=1
        )
        # Run the tests only when the button is pressed
        if st.button("Test coefficients"):
            # Number of observations and predictors
            n, p = X.shape
            # Residual degrees of freedom
            df = n - p - 1
            # Construct design matrix including intercept
            X_design = np.column_stack([
                np.ones(n),
                X.to_numpy(dtype=float)
            ])

            # Check degrees of freedom and matrix rank
            if n <= p + 1:
                st.error(
                    "Insufficient observations for coefficient tests."
                )
            elif np.linalg.matrix_rank(X_design) < p + 1:
                st.error(
                    "The design matrix does not have full column rank. "
                    "Check for redundant or perfectly correlated predictors."
                )
            elif not np.isfinite(X_design).all():
                st.error("The predictor matrix contains invalid values.")
            else:
                # STEP 1: Obtain residuals and RSS
                predictions = model.predict(X)
                residuals = y.to_numpy() - predictions
                rss = np.sum(residuals ** 2)
                # STEP 2: Estimate error variance
                s_squared = rss / df

                # STEP 3: Coefficient covariance matrix
                XtX = X_design.T @ X_design
                XtX_inverse = np.linalg.inv(XtX)
                covariance_matrix = s_squared * XtX_inverse
                # STEP 4: Coefficient standard errors
                standard_errors = np.sqrt(
                    np.diag(covariance_matrix)
                )
                # STEP 5: Estimated coefficients
                coefficients = np.concatenate([
                    [model.intercept_],
                    model.coef_.ravel()
                ])
                # STEP 6: Calculate t-statistics
                t_values = coefficients / standard_errors

                # STEP 7: Two-sided p-values
                p_values = 2 * stats.t.sf(
                    np.abs(t_values),
                    df=df
                )

                # STEP 8: Two-sided critical value
                t_critical = stats.t.ppf(
                    1 - alpha / 2,
                    df=df
                )
                # Build the coefficient table
                term_names = ["Intercept"] + list(X.columns)
                coefficient_table = pd.DataFrame({
                    "Term": term_names,
                    "Coefficient": coefficients,
                    "Standard Error": standard_errors,
                    "t-statistic": t_values,
                    "p-value": p_values,
                    "Decision": [
                        "Reject H0" if pv < alpha
                        else "Fail to reject H0"
                        for pv in p_values
                    ]
                })
                # Save results so the plot can update independently
                st.session_state["t_test_results"] = {
                    "table": coefficient_table,
                    "df": df,
                    "alpha": alpha,
                    "t_critical": t_critical,
                    "n": n,
                    "p": p,
                    "s_squared": s_squared,
                    "model_type": test_model,
                    "model_terms": tuple(X.columns),
                    "response": response,
                    "poly_degree": degree if test_model == "Polynomial regression" else None,
                    "poly_variable": poly_var if test_model == "Polynomial regression" else None,
                }
        # DISPLAY THE RESULTS
        if "t_test_results" in st.session_state:
            test = st.session_state["t_test_results"]
            # Only show results for the alpha value used
            if (
                test["alpha"] == alpha
                and test["model_type"] == test_model
                and test["model_terms"] == tuple(X.columns)
                and test["response"] == response
                and test["poly_degree"] == (
                    degree if test_model == "Polynomial regression" else None
                )
                and test["poly_variable"] == (
                    poly_var if test_model == "Polynomial regression" else None
                )
            ):
                st.write("Number of observations:", test["n"])
                st.write("Number of predictors:", test["p"])
                st.write("Residual degrees of freedom:", test["df"])
                st.write(
                    "Estimated error variance:",
                    round(test["s_squared"], 4)
                )
                st.write(
                    "Critical t-values:",
                    round(-test["t_critical"], 4),
                    round(test["t_critical"], 4)
                )
                st.dataframe(
                    test["table"].style.format({
                        "Coefficient": "{:.4f}",
                        "Standard Error": "{:.4f}",
                        "t-statistic": "{:.4f}",
                        "p-value": "{:.4g}"
                    })
                )
                # VISUALIZE THE T-TEST
                st.subheader("Visualize an Individual Coefficient Test")
                selected_term = st.selectbox(
                    "Select a coefficient",
                    test["table"]["Term"].tolist()
                )
                selected_row = test["table"].loc[
                    test["table"]["Term"] == selected_term
                ].iloc[0]

                observed_t = float(selected_row["t-statistic"])
                observed_p = float(selected_row["p-value"])

                df = test["df"]
                critical = test["t_critical"]
                # Set horizontal range for the graph
                limit = max(
                    4,
                    abs(observed_t) + 1,
                    critical + 1
                )
                x_values = np.linspace(-limit, limit, 1000)
                y_values = stats.t.pdf(x_values, df=df)
                fig, ax = plt.subplots(figsize=(9, 5))
                # Plot Student's t-distribution
                ax.plot(
                    x_values,
                    y_values,
                    color="navy",
                    label=f"t-distribution (df={df})"
                )

                # Shade left rejection region
                ax.fill_between(
                    x_values,
                    y_values,
                    where=x_values <= -critical,
                    color="red",
                    alpha=0.25
                )
                # Shade right rejection region
                ax.fill_between(
                    x_values,
                    y_values,
                    where=x_values >= critical,
                    color="red",
                    alpha=0.25,
                    label="Rejection regions"
                )
                # Critical limits
                ax.axvline(
                    -critical,
                    color="red",
                    linestyle="--",
                    label=f"Critical values: ±{critical:.3f}"
                )
                ax.axvline(
                    critical,
                    color="red",
                    linestyle="--"
                )
                # Observed t-statistic
                ax.axvline(
                    observed_t,
                    color="green",
                    linewidth=2.5,
                    label=f"Observed t = {observed_t:.3f}"
                )
                ax.set_xlabel("t-statistic")
                ax.set_ylabel("Probability density")
                ax.set_title(
                    f"Two-sided t-test: {selected_term}"
                )
                ax.legend()
                ax.grid(alpha=0.2)
                st.pyplot(fig)
                plt.close(fig)
                # STATISTICAL CONCLUSION
                st.write("H0: The population coefficient equals zero.")
                st.write("H1: The population coefficient is not zero.")

                st.write("Observed t:", round(observed_t, 4))
                st.write("Two-sided p-value:", round(observed_p, 6))

                if observed_p < alpha:
                    st.success(
                        f"Reject H0 at alpha = {alpha}. "
                        "The coefficient is statistically different "
                        "from zero under the model assumptions."
                    )
                else:
                    st.info(
                        f"Fail to reject H0 at alpha = {alpha}. "
                        "There is insufficient evidence that the "
                        "coefficient differs from zero."
                    )


    #F-test for nested regression models
    st.subheader("Nested Model F-Test")

    #Create a list of available predictors
    available_terms = predictors.copy()

    #Add polynomial terms for quantitative predictors
    for var in quantitative:
        available_terms.append(f"{var}^2")
        available_terms.append(f"{var}^3")

    #Add interaction terms for quantitative predictors
    for i in range(len(quantitative)):
        for j in range(i + 1, len(quantitative)):
            available_terms.append(
                f"{quantitative[i]} * {quantitative[j]}"
            )

    #Select predictors for the reduced and full models
    reduced_vars = st.multiselect("Reduced model predictors", available_terms)
    full_vars = st.multiselect("Full model predictors", available_terms)

    #Select significance level
    f_alpha = st.selectbox(
        "F-test significance level",
        [0.01, 0.05, 0.10],
        index=1
    )

    if st.button("Compare nested models"):

        #Check that the full model contains all reduced predictors
        if not set(reduced_vars).issubset(set(full_vars)):
            st.error("The full model must contain all reduced model predictors.")

        elif len(full_vars) <= len(reduced_vars):
            st.error("The full model must contain additional predictors.")

        else:
            #Identify original variables needed for both models
            needed_vars = predictors.copy()

            #Use identical complete-case observations for both models
            sub = data[[response] + needed_vars].dropna().copy()
            y = sub[response]

            #Create polynomial terms
            for var in quantitative:
                sub[f"{var}^2"] = sub[var] ** 2
                sub[f"{var}^3"] = sub[var] ** 3

            #Create interaction terms
            for i in range(len(quantitative)):
                for j in range(i + 1, len(quantitative)):
                    x1 = quantitative[i]
                    x2 = quantitative[j]
                    sub[f"{x1} * {x2}"] = sub[x1] * sub[x2]

            #Convert categorical predictors into dummy variables
            expanded = pd.get_dummies(
                sub[available_terms],
                columns=[c for c in predictors if c in categorical],
                drop_first=True,
                dtype=float
            )

            #Identify columns for each model
            def get_columns(selected):
                columns = []
                for term in selected:
                    if term in categorical:
                        columns.extend([
                            c for c in expanded.columns
                            if c.startswith(f"{term}_")
                        ])
                    else:
                        columns.append(term)
                return columns

            reduced_cols = get_columns(reduced_vars)
            full_cols = get_columns(full_vars)

            X_reduced = expanded[reduced_cols]
            X_full = expanded[full_cols]

            #Add intercept columns
            X0 = np.column_stack([np.ones(len(sub)), X_reduced])
            X1 = np.column_stack([np.ones(len(sub)), X_full])

            #Number of observations and predictors
            n = len(sub)
            p0 = np.linalg.matrix_rank(X0)
            p1 = np.linalg.matrix_rank(X1)

            #Check that the models have sufficient degrees of freedom
            if n <= p1:
                st.error("Insufficient residual degrees of freedom.")

            elif p1 <= p0:
                st.error("The full model does not add independent predictors.")

            elif np.linalg.matrix_rank(np.column_stack([X1, X0])) > p1:
                st.error("The reduced model is not nested within the full model.")

            else:
                #Fit the reduced and full regression models
                m0 = LinearRegression().fit(X_reduced, y)
                m1 = LinearRegression().fit(X_full, y)

                #Calculate predicted values
                pred0 = m0.predict(X_reduced)
                pred1 = m1.predict(X_full)

                #Calculate residual sum of squares
                rss0 = np.sum((y - pred0)**2)
                rss1 = np.sum((y - pred1)**2)

                #Calculate degrees of freedom
                df1 = p1 - p0
                df2 = n - p1

                #Calculate F-statistic
                if rss1 <= 1e-12:
                    st.error("Full model has approximately zero residual error.")
                    st.stop()

                f_stat = ((rss0 - rss1) / df1) / (rss1 / df2)

                #Calculate p-value and critical F-value
                p_value = stats.f.sf(f_stat, df1, df2)
                f_critical = stats.f.ppf(1 - f_alpha, df1, df2)

                #Display model comparison results
                st.write("Number of observations:", n)
                st.write("Reduced model RSS:", round(rss0, 4))
                st.write("Full model RSS:", round(rss1, 4))
                st.write("Numerator degrees of freedom:", df1)
                st.write("Denominator degrees of freedom:", df2)
                st.write("F-statistic:", round(f_stat, 4))
                st.write("Critical F-value:", round(f_critical, 4))
                st.write("p-value:", round(p_value, 6))

                #Visualize the F-test
                st.subheader("F-Test Visualization")

                #Set horizontal range for the graph
                limit = max(5, f_critical + 2, f_stat + 2)
                x_values = np.linspace(0, limit, 1000)
                y_values = stats.f.pdf(x_values, df1, df2)

                fig, ax = plt.subplots(figsize=(9, 5))

                #Plot F-distribution
                ax.plot(x_values, y_values, color="navy",
                        label=f"F-distribution (df1={df1}, df2={df2})")

                #Shade rejection region
                ax.fill_between(
                    x_values,
                    y_values,
                    where=x_values >= f_critical,
                    color="red",
                    alpha=0.25,
                    label="Rejection region"
                )

                #Display critical F-value
                ax.axvline(
                    f_critical,
                    color="red",
                    linestyle="--",
                    label=f"Critical F = {f_critical:.3f}"
                )

                #Display observed F-statistic
                ax.axvline(
                    f_stat,
                    color="green",
                    linewidth=2.5,
                    label=f"Observed F = {f_stat:.3f}"
                )

                ax.set_xlabel("F-statistic")
                ax.set_ylabel("Probability density")
                ax.set_title("Nested Model F-Test")
                ax.legend()
                ax.grid(alpha=0.2)
                st.pyplot(fig)
                plt.close(fig)

                #Statistical conclusion
                st.write("H0: The additional coefficients in the full model equal zero.")
                st.write("H1: At least one additional coefficient is not zero.")

                if p_value < f_alpha:
                    st.success(
                        f"Reject H0 at alpha = {f_alpha}. "
                        "The full model provides a statistically significant "
                        "improvement over the reduced model."
                    )
                else:
                    st.info(
                        f"Fail to reject H0 at alpha = {f_alpha}. "
                        "There is insufficient evidence that the additional "
                        "predictors improve the model."
                    )



    #10-fold cross-validation
    st.subheader("Cross-Validation")

    #Select models to compare
    cv_models = st.multiselect(
        "Select models to compare",
        ["Linear regression", "Polynomial regression", "Interaction regression"],
        default=["Linear regression", "Polynomial regression", "Interaction regression"]
    )

    #Allow the user to customize the random state
    random_state = st.number_input(
        "Random state",
        min_value=0,
        max_value=10000,
        value=1,
        step=1
    )

    if st.button("Run 10-fold CV"):

        #Check that predictors are selected
        if not quantitative:
            st.warning("Select at least one quantitative predictor.")

        elif "Polynomial regression" in cv_models and not quantitative:
            st.warning("Select a polynomial predictor.")

        elif "Interaction regression" in cv_models and len(quantitative) < 2:
            st.warning("Select at least two quantitative predictors.")

        elif not cv_models:
            st.warning("Select at least one model.")

        else:
            #Use the same complete-case observations for all models
            cv_vars = list(dict.fromkeys(
                quantitative + [c for c in predictors if c in categorical]
            ))
            clean = data[[response] + cv_vars].dropna()
            X = clean[cv_vars]
            y = clean[response]

            #Create the same 10 folds for every model
            if len(clean) < 10:
                st.error("At least 10 complete observations are required.")

            else:
                kf = KFold(
                    n_splits=10,
                    shuffle=True,
                    random_state=int(random_state)
                )

                #Store cross-validation results
                results = []

                for model_name in cv_models:
                    fold_mse = []

                    #Fit on training folds and evaluate on test fold
                    for train_index, test_index in kf.split(X):
                        X_train = X.iloc[train_index]
                        X_test = X.iloc[test_index]
                        y_train = y.iloc[train_index]
                        y_test = y.iloc[test_index]

                        #Linear regression
                        if model_name == "Linear regression":
                            preprocessor = ColumnTransformer([
                                ("numeric", "passthrough", quantitative),
                                ("categorical", OneHotEncoder(
                                    handle_unknown="ignore"
                                ), [c for c in cv_vars if c in categorical])
                            ])

                        #Polynomial regression
                        elif model_name == "Polynomial regression":
                            preprocessor = ColumnTransformer([
                                ("polynomial", PolynomialFeatures(
                                    degree=degree,
                                    include_bias=False
                                ), [poly_var])
                            ])

                        #Interaction regression
                        else:
                            preprocessor = ColumnTransformer([
                                ("interaction", PolynomialFeatures(
                                    degree=2,
                                    interaction_only=True,
                                    include_bias=False
                                ), [x1, x2])
                            ])

                        #Fit transformations and regression on training data
                        pipeline = Pipeline([
                            ("preprocessor", preprocessor),
                            ("model", LinearRegression())
                        ])

                        pipeline.fit(X_train, y_train)

                        #Predict held-out observations
                        predictions = pipeline.predict(X_test)

                        #Calculate mean squared error
                        mse = mean_squared_error(y_test, predictions)
                        fold_mse.append(mse)

                    #Save average and standard deviation of MSE
                    results.append({
                        "Model": model_name,
                        "Mean CV MSE": np.mean(fold_mse),
                        "SD CV MSE": np.std(fold_mse, ddof=1)
                    })

                #Display model comparison table
                results_table = pd.DataFrame(results)
                results_table = results_table.sort_values("Mean CV MSE")

                st.dataframe(
                    results_table.style.format({
                        "Mean CV MSE": "{:.4f}",
                        "SD CV MSE": "{:.4f}"
                    })
                )

                #Identify model with lowest CV MSE
                best_model = results_table.iloc[0]["Model"]
                st.success(f"Lowest CV MSE: {best_model}")
else:
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, roc_curve, roc_auc_score
    from scipy.special import expit
    classification_mode = st.selectbox("Classification analysis", ["Single model (Classification 1)", "Compare models (Classification 2)", "Regularized logistic regression"])
    if classification_mode == "Regularized logistic regression":
        regularized_classification()
        st.stop()
    if classification_mode == "Compare models (Classification 2)":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from scipy.stats import norm, multivariate_normal
        import statsmodels.api as sm
        st.title("Classification Explorer: Model comparison")
        file = st.file_uploader("Choose a CSV file", type="csv", key="comparison_file")
        if file is None:
            st.stop()
        data = pd.read_csv(file)
        st.dataframe(data.head())
        st.write("Dimensions:", data.shape)
        st.dataframe(data.isna().sum())
        responses = [c for c in data.columns if data[c].nunique() == 2]
        if not responses:
            st.warning("A binary response is required.")
            st.stop()
        exam=exam_data(data)
        response = st.selectbox("Response variable", responses,index=responses.index(exam_targets(data)[1]) if exam else 0)
        positive = st.selectbox("Positive class", sorted(data[response].dropna().astype(str).unique()), index=1)
        predictors = st.multiselect("Numerical predictors", [c for c in data.select_dtypes(include=np.number).columns if c != response and (not exam or c not in exam_targets(data))])
        divisor = st.number_input("Divide predictors by (use 1000 for Default dollars)", min_value=0.000001, value=1.0)
        seed = st.number_input("Random state", min_value=0, value=1 if exam else 7, step=1, disabled=exam)
        if not predictors:
            st.stop()
        clean = data[[response]+predictors].replace([np.inf,-np.inf],np.nan).dropna()
        X = clean[predictors]/divisor
        y = clean[response].astype(str)
        if y.nunique() != 2:
            st.warning("Both classes must be present.")
            st.stop()
        negative = next(c for c in y.unique() if c != positive)
        try:
            tr,va,te=shared_split(data if exam else clean,int(seed),exam_targets(data)[1] if exam else response)
            Xtr,Xval,Xtest=[X.loc[idx] for idx in (tr,va,te)]
            ytr,yval,ytest=[y.loc[idx] for idx in (tr,va,te)]
        except ValueError as e:
            st.error(str(e))
            st.stop()
        if any(s.nunique()!=2 for s in [ytr,yval,ytest]) or len(Xtr)<25:
            st.warning("Each split needs both classes and training needs at least 25 rows.")
            st.stop()
        st.write("Training / validation / test:", len(ytr),len(yval),len(ytest))
        st.dataframe(pd.DataFrame({"Training":ytr.value_counts(),"Validation":yval.value_counts(),"Test":ytest.value_counts()}))
        st.subheader("Class separation and assumptions")
        for label in [negative,positive]:
            group = Xtr.loc[ytr==label]
            st.write(label, "means, covariance and correlation")
            st.dataframe(group.mean())
            st.dataframe(group.cov())
            st.dataframe(group.corr())
        for feature in predictors:
            fig, axes = plt.subplots(1,3,figsize=(12,3))
            for j,(label,color) in enumerate([(negative,"tab:blue"),(positive,"tab:orange")]):
                values = Xtr.loc[ytr==label,feature]
                axes[0].hist(values,bins=25,density=True,alpha=.45,color=color,label=label)
                axes[j+1].hist(values,bins=20,density=True,alpha=.4,color=color)
                if values.std(ddof=0)>0:
                    gx = np.linspace(values.min(),values.max(),200)
                    axes[j+1].plot(gx,norm.pdf(gx,values.mean(),values.std(ddof=0)),color="black")
                axes[j+1].set_title(label)
            axes[0].legend()
            fig.suptitle(feature)
            st.pyplot(fig)
            plt.close(fig)
        def metrics(name,t,actual,p):
            pred = np.where(p>t,positive,negative)
            tn,fp,fn,tp = confusion_matrix(actual,pred,labels=[negative,positive]).ravel()
            return {"Method":name,"Threshold":t,"TN":tn,"FP":fp,"FN":fn,"TP":tp,"Accuracy":(tn+tp)/len(actual),"Error":(fp+fn)/len(actual),"Sensitivity":tp/(tp+fn),"Specificity":tn/(tn+fp),"FPR":fp/(tn+fp),"Precision":tp/(tp+fp) if tp+fp else np.nan}
        majority = ytr.mode().iloc[0]
        st.write("Majority-class benchmark:")
        st.dataframe(pd.DataFrame([metrics("Always "+majority,.5,yval,np.full(len(yval),float(majority==positive)))]))
        candidates = {}
        knn_rows = []
        for k in [1,5,25]:
            candidate = make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=k)).fit(Xtr,ytr)
            p = candidate.predict_proba(Xval)[:,list(candidate.classes_).index(positive)]
            candidates[k] = candidate
            row = metrics("KNN",.5,yval,p)
            knn_rows.append({"K":k,"Validation AUC":roc_auc_score(yval==positive,p),"Accuracy at 0.5":row["Accuracy"],"Sensitivity at 0.5":row["Sensitivity"]})
        knn_table = pd.DataFrame(knn_rows).set_index("K")
        best_k = int(knn_table["Validation AUC"].idxmax())
        st.subheader("KNN selection")
        st.dataframe(knn_table)
        st.write("Chosen K:",best_k)
        st.dataframe(Xtr.std())
        models = {"Logistic":LogisticRegression(C=1e10,solver="lbfgs",max_iter=10000,tol=1e-10),"LDA":LDA(store_covariance=True),"QDA":QDA(store_covariance=True),"Gaussian NB":GaussianNB(),"KNN":candidates[best_k]}
        probabilities = {}
        for name,model in list(models.items()):
            try:
                if name!="KNN":
                    model.fit(Xtr,ytr)
                p = model.predict_proba(Xval)[:,list(model.classes_).index(positive)]
                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite probabilities")
                probabilities[name] = p
            except Exception as e:
                st.warning(f"{name} unavailable: {e}")
                del models[name]
        if not models:
            st.stop()
        thresholds = [.5,.2,.1]
        rows = [metrics(name,t,yval,p) for name,p in probabilities.items() for t in thresholds]
        st.subheader("Validation comparison")
        st.dataframe(pd.DataFrame(rows))
        fig,ax = plt.subplots()
        auc_rows = []
        for name,p in probabilities.items():
            fpr,tpr,_ = roc_curve(yval==positive,p)
            auc = roc_auc_score(yval==positive,p)
            auc_rows.append({"Method":name,"Validation AUC":auc})
            ax.plot(fpr,tpr,label=f"{name}: {auc:.3f}")
        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set(xlabel="False positive rate",ylabel="Sensitivity")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(pd.DataFrame(auc_rows))
        name = st.selectbox("Inspect classifier",list(models))
        model = models[name]
        p = probabilities[name]
        i = list(model.classes_).index(positive)
        if name in ["Logistic","LDA"]:
            st.dataframe(pd.Series((1 if i==1 else -1)*np.r_[model.intercept_[0],model.coef_[0]],index=["Intercept"]+predictors))
        if name=="Logistic":
            try:
                inference = sm.Logit((ytr==positive).astype(int),sm.add_constant(Xtr,has_constant="add")).fit(disp=False)
                st.dataframe(pd.DataFrame({"Coefficient":inference.params,"SE":inference.bse,"z":inference.tvalues,"p-value":inference.pvalues}))
            except Exception as e:
                st.warning(str(e))
        if name in ["LDA","QDA","Gaussian NB"]:
            st.write("Class priors and means")
            st.dataframe(pd.Series(model.class_prior_ if name=="Gaussian NB" else model.priors_,index=model.classes_))
            st.dataframe(pd.DataFrame(model.theta_ if name=="Gaussian NB" else model.means_,index=model.classes_,columns=predictors))
            if name=="LDA":
                st.dataframe(pd.DataFrame(model.covariance_,index=predictors,columns=predictors))
            elif name=="QDA":
                for label,cov in zip(model.classes_,model.covariance_):
                    st.write(label)
                    st.dataframe(pd.DataFrame(cov,index=predictors,columns=predictors))
            else:
                st.dataframe(pd.DataFrame(model.var_,index=model.classes_,columns=predictors))
        customer = Xval.iloc[[int(np.argmax(probabilities.get("Gaussian NB",p)))]]
        if name=="Gaussian NB":
            factors = norm.pdf(customer.to_numpy(),loc=model.theta_,scale=np.sqrt(model.var_))
            weighted = model.class_prior_*factors.prod(axis=1)
            st.write("Example observation and density calculation")
            st.dataframe(customer)
            st.dataframe(pd.DataFrame(factors,index=model.classes_,columns=predictors))
            st.dataframe(pd.DataFrame({"Prior":model.class_prior_,"Weighted density":weighted,"Posterior":weighted/weighted.sum() if weighted.sum() else np.nan,"Model probability":model.predict_proba(customer)[0]},index=model.classes_))
        if name=="KNN":
            distances,positions = model.named_steps["kneighborsclassifier"].kneighbors(model.named_steps["standardscaler"].transform(customer))
            st.dataframe(customer)
            st.dataframe(pd.DataFrame({"Position":positions[0],"Distance":distances[0],"Class":ytr.iloc[positions[0]].to_numpy()}))
            st.write("Manual positive vote:",np.mean(ytr.iloc[positions[0]]==positive))
        for t in thresholds:
            r = metrics(name,t,yval,p)
            st.write("Threshold:",t)
            st.dataframe(pd.DataFrame([[r["TN"],r["FP"]],[r["FN"],r["TP"]]],index=[f"Actual {negative}",f"Actual {positive}"],columns=[f"Predicted {negative}",f"Predicted {positive}"]))
        curve = pd.DataFrame([metrics(name,t,yval,p) for t in np.linspace(.01,.99,99)])
        fig,ax = plt.subplots()
        ax.plot(curve.Threshold,curve.Error,label="Overall error")
        ax.plot(curve.Threshold,1-curve.Sensitivity,label="Missed positive rate")
        ax.plot(curve.Threshold,curve.FPR,label="False alarm rate")
        ax.legend()
        ax.set(xlabel="Threshold",ylabel="Error rate")
        st.pyplot(fig)
        plt.close(fig)
        if len(predictors)==2:
            a,b = predictors
            xx,yy = np.meshgrid(np.linspace(Xtr[a].min(),Xtr[a].max(),160),np.linspace(Xtr[b].min(),Xtr[b].max(),160))
            grid = pd.DataFrame({a:xx.ravel(),b:yy.ravel()})
            pg = model.predict_proba(grid)[:,i].reshape(xx.shape)
            fig,axes = plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True)
            for ax,t in zip(axes,thresholds):
                ax.contourf(xx,yy,(pg>t).astype(int),levels=[-.5,.5,1.5],colors=["tab:blue","tab:orange"],alpha=.15)
                if pg.min()<t<pg.max():
                    ax.contour(xx,yy,pg,levels=[t],colors="black")
                for label,color in [(negative,"tab:blue"),(positive,"tab:orange")]:
                    group = Xtr.loc[ytr==label]
                    if label==negative:
                        group = group.sample(min(600,len(group)),random_state=int(seed))
                    ax.scatter(group[a],group[b],s=9,alpha=.4,color=color,label=label)
                ax.set(title=f"{name}: {t:.2f}",xlabel=a,ylabel=b)
            axes[0].legend()
            st.pyplot(fig)
            plt.close(fig)
        st.subheader("Final test evaluation")
        chosen = st.selectbox("Final model",list(models))
        cutoff = st.slider("Final threshold",.01,.99,.5,.01)
        if st.button("Evaluate selected model on final test set"):
            final = models[chosen]
            pt = final.predict_proba(Xtest)[:,list(final.classes_).index(positive)]
            st.dataframe(pd.DataFrame([metrics(chosen,cutoff,ytest,pt)]))
            st.write("Test AUC:",roc_auc_score(ytest==positive,pt))
            st.dataframe(pd.DataFrame({'CSV row index':ytest.index,'Observed':ytest.to_numpy(),'Probability':pt,'Predicted':np.where(pt>cutoff,positive,negative)}))
            fpr,tpr,_=roc_curve(ytest==positive,pt)
            m=metrics(chosen,cutoff,ytest,pt)
            fig,ax=plt.subplots(); ax.plot(fpr,tpr); ax.plot([0,1],[0,1],'--'); ax.scatter(m['FPR'],m['Sensitivity'],label=f'Cutoff {cutoff}'); ax.set(xlabel='False positive rate',ylabel='Sensitivity'); ax.legend(); st.pyplot(fig); plt.close(fig)
        st.stop()
    st.title("Classification Explorer")
    file = st.file_uploader("Choose a CSV file", type="csv", key="classification_file")
    if file is None:
        st.info("Upload a dataset.")
        st.stop()
    data = pd.read_csv(file)
    st.subheader("Data overview")
    st.write("Dimensions (rows, columns):", data.shape)
    st.dataframe(data.head(10))
    st.write("Missing values:")
    st.dataframe(data.isna().sum())
    responses = [c for c in data.columns if data[c].nunique() == 2]
    if not responses:
        st.warning("A response with two classes is required.")
        st.stop()
    response = st.selectbox("Response variable", responses)
    st.dataframe(data[response].value_counts())
    numeric = [c for c in data.select_dtypes(include=np.number).columns if c != response and c not in exam_targets(data)]
    predictors = st.multiselect("Predictor variables", numeric)
    algorithm = st.selectbox("Classification algorithm", ["Logistic regression", "LDA"])
    positive = st.selectbox("Positive class", sorted(data[response].dropna().astype(str).unique()))
    threshold = st.slider("Probability threshold", 0.0, 1.0, 0.5, 0.01)
    split = st.selectbox("Training and test split", ["Random", "By column"])
    if split == "Random":
        test_size = st.slider("Test proportion", 0.1, 0.5, 0.2, 0.05)
        random_state = st.number_input("Random state", min_value=0, value=1, step=1)
    else:
        split_col = st.selectbox("Split column", numeric) if numeric else None
        if split_col is None:
            st.stop()
        cutoff = st.number_input("Train on values below", value=float(data[split_col].median()))
    if not predictors:
        st.info("Select at least one numeric predictor.")
        st.stop()
    cols = list(dict.fromkeys([response] + predictors + ([split_col] if split == "By column" else [])))
    clean = data[cols].replace([np.inf, -np.inf], np.nan).dropna()
    X = clean[predictors]
    y = clean[response].astype(str)
    if y.nunique() != 2 or y.value_counts().min() < 2:
        st.warning("Both classes need at least two complete observations.")
        st.stop()
    negative = next(c for c in y.unique() if c != positive)
    try:
        if split == "Random":
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=int(random_state), stratify=y)
        else:
            train = clean[split_col] < cutoff
            Xtr, Xte, ytr, yte = X.loc[train], X.loc[~train], y.loc[train], y.loc[~train]
        if ytr.nunique() != 2 or yte.nunique() != 2 or len(Xtr) <= 2:
            st.warning("Both training and test sets must contain both classes, with more than two training observations.")
            st.stop()
        if algorithm == "Logistic regression":
            model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=10000, tol=1e-10)
        else:
            model = LDA(store_covariance=True)
        model.fit(Xtr, ytr)
        i_positive = list(model.classes_).index(positive)
        probabilities = model.predict_proba(Xte)[:, i_positive]
        predictions = np.where(probabilities > threshold, positive, negative)
    except (ValueError, np.linalg.LinAlgError) as e:
        st.error(str(e))
        st.stop()
    st.write("Training observations:", len(ytr))
    st.write("Test observations:", len(yte))
    sign = 1 if i_positive == 1 else -1
    st.subheader("Model coefficients")
    st.dataframe(pd.DataFrame({"Term": ["Intercept"] + predictors, "Coefficient": sign * np.r_[model.intercept_[0], model.coef_[0]]}))
    if algorithm == "Logistic regression":
        import statsmodels.api as sm
        try:
            inference = sm.Logit((ytr == positive).astype(int), sm.add_constant(Xtr, has_constant="add")).fit(disp=False)
            st.subheader("Coefficient hypothesis testing")
            st.dataframe(pd.DataFrame({"Coefficient": inference.params, "SE": inference.bse, "z": inference.tvalues, "p-value": inference.pvalues}))
        except Exception as e:
            st.warning(f"Coefficient tests unavailable: {e}")
        fig, ax = plt.subplots()
        score_grid = np.linspace(-5, 5, 250)
        ax.plot(score_grid, expit(score_grid))
        ax.axhline(threshold, linestyle="--", color="gray")
        ax.set(xlabel="Linear score", ylabel=f"Probability of {positive}")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.write("Class priors:")
        st.dataframe(pd.Series(model.priors_, index=model.classes_))
        st.write("Class means:")
        st.dataframe(pd.DataFrame(model.means_, index=model.classes_, columns=predictors))
        st.write("Shared covariance:")
        st.dataframe(pd.DataFrame(model.covariance_, index=predictors, columns=predictors))
    st.subheader("Confusion matrix")
    cm = confusion_matrix(yte, predictions, labels=[negative, positive])
    st.dataframe(pd.DataFrame(cm, index=[f"Actual {negative}", f"Actual {positive}"], columns=[f"Predicted {negative}", f"Predicted {positive}"]))
    tn, fp, fn, tp = cm.ravel()
    accuracy = accuracy_score(yte, predictions)
    st.write("Accuracy:", accuracy)
    st.write("Error rate:", 1 - accuracy)
    st.write("Sensitivity:", recall_score(yte, predictions, pos_label=positive, zero_division=0))
    st.write("Specificity:", recall_score(yte, predictions, pos_label=negative, zero_division=0))
    st.write("False positive rate:", fp / (fp + tn))
    st.write("Precision:", precision_score(yte, predictions, pos_label=positive, zero_division=0))
    st.write("Negative predictive value:", tn / (tn + fn) if tn + fn else 0)
    st.write("Majority-class benchmark accuracy:", np.mean(yte == ytr.mode().iloc[0]))
    st.subheader("Predicted probabilities")
    st.dataframe(pd.DataFrame({"Actual": yte, "Probability": probabilities, "Predicted": predictions}))
    fig, ax = plt.subplots()
    ax.hist(probabilities, bins=25, edgecolor="white")
    ax.axvline(threshold, linestyle="--", color="black")
    ax.set(xlabel=f"Probability of {positive}", ylabel="Observations")
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("ROC curve")
    fpr, tpr, _ = roc_curve(yte == positive, probabilities)
    st.write("AUC:", roc_auc_score(yte == positive, probabilities))
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="Sensitivity")
    st.pyplot(fig)
    plt.close(fig)
    if len(predictors) == 2:
        st.subheader("Classification regions")
        x1, x2 = predictors
        xx, yy = np.meshgrid(np.linspace(Xtr[x1].min(), Xtr[x1].max(), 200), np.linspace(Xtr[x2].min(), Xtr[x2].max(), 200))
        grid = pd.DataFrame({x1: xx.ravel(), x2: yy.ravel()})
        p = model.predict_proba(grid)[:, i_positive].reshape(xx.shape)
        fig, ax = plt.subplots()
        ax.contourf(xx, yy, (p > threshold).astype(int), levels=[-0.5, 0.5, 1.5], colors=["tab:blue", "tab:orange"], alpha=0.15)
        if p.min() < threshold < p.max():
            ax.contour(xx, yy, p, levels=[threshold], colors="black")
        for label, color in [(negative, "tab:blue"), (positive, "tab:orange")]:
            rows = ytr == label
            ax.scatter(Xtr.loc[rows, x1], Xtr.loc[rows, x2], color=color, label=label, alpha=0.5)
        ax.set(xlabel=x1, ylabel=x2)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Predict new observation")
    values = {c: st.number_input(c, value=float(Xtr[c].mean()), key=f"classification_new_{c}") for c in predictors}
    probability = model.predict_proba(pd.DataFrame([values], columns=predictors))[0, i_positive]
    st.write(f"Probability of {positive}:", probability)
    st.write("Prediction:", positive if probability > threshold else negative)
