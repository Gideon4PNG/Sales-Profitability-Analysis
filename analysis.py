"""Sales profitability analysis using simulated transaction data.

Profit includes product and shipping costs only. Discount scenarios assume
unchanged sales quantities and costs; they are not forecasts of actual profit.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(data, group, detailed=False):
    """Calculate financial totals and weighted profit margins by group."""
    metrics = dict(revenue=('revenue', 'sum'),
                   total_cost=('total_cost', 'sum'), profit=('profit', 'sum'))
    if detailed:
        metrics = dict(orders=('order_id', 'nunique'),
                       quantity=('quantity', 'sum'), **metrics,
                       average_discount=('discount_pct', 'mean'))
    result = data.groupby(group, observed=True).agg(**metrics).reset_index()
    result['profit_margin'] = 100 * result['profit'] / result['revenue'].replace(0, np.nan)
    return result


def display(title, data):
    print(f'\n{title}')
    print(data.round(2).to_string(index=False))


def main():
    # 1. Load and inspect data
    root = Path(__file__).resolve().parent
    source = root / 'data' / 'sales.csv'
    if not source.exists():
        source = root / 'sales.csv'
    file = pd.read_csv(source)
    print(file.head())
    file.info()
    print(file.describe())
    print(file.isna().sum())
    duplicates = file[file.duplicated('order_id', keep=False)]
    print(duplicates)
    if file.isna().any().any() or not duplicates.empty:
        raise ValueError('Resolve missing values or duplicate order IDs before analysis.')

    # 2. Prepare data and calculate financial metrics
    file['order_date'] = pd.to_datetime(file['order_date'])
    file['order_month'] = file['order_date'].dt.to_period('M').astype(str)
    file['revenue'] = file['quantity'] * file['unit_price'] * (1 - file['discount_pct'] / 100)
    file['total_cost'] = file['quantity'] * file['unit_cost'] + file['shipping_cost']
    file['profit'] = file['revenue'] - file['total_cost']
    file['profit_margin'] = 100 * file['profit'] / file['revenue'].replace(0, np.nan)

    revenue = file['revenue'].sum()
    cost = file['total_cost'].sum()
    profit = file['profit'].sum()
    margin = 100 * profit / revenue if revenue else np.nan
    print(f'\nRevenue: ${revenue:,.2f}\nCost: ${cost:,.2f}\nProfit: ${profit:,.2f}\nMargin: {margin:.2f}%')

    # 3. Analyze product, customer and time-based performance
    category = summarize(file, 'product_category')
    segment = summarize(file, 'customer_segment', detailed=True)
    segment['profit_per_order'] = segment['profit'] / segment['orders']
    daily = summarize(file, 'order_date')
    monthly = summarize(file, 'order_month', detailed=True)
    for title, table in [('Product analysis', category), ('Customer analysis', segment),
                         ('Daily analysis', daily), ('Monthly analysis', monthly)]:
        display(title, table)

    # 4. Investigate discount effectiveness and excessive discounts
    file['discount_group'] = pd.cut(file['discount_pct'],
                                    bins=[0, 5, 10, 15, 20, 25, 100],
                                    include_lowest=True)
    discount = summarize(file, 'discount_group', detailed=True).drop(columns='average_discount')
    discount['profit_per_order'] = discount['profit'] / discount['orders']
    discount['quantity_per_order'] = discount['quantity'] / discount['orders']
    high_discount = summarize(file[file['discount_pct'] > 25],
                              ['product_category', 'customer_segment'], detailed=True)
    high_discount = high_discount.sort_values('profit')
    display('Discount analysis', discount)
    display('Discounts above 25%', high_discount)

    # 5. Test alternative discount caps for cleaning products
    cleaning = file[file['product_category'] == 'Cleaning'].copy()
    cleaning['gross_revenue'] = cleaning['quantity'] * cleaning['unit_price']
    cleaning['break_even_discount'] = 100 * (1 - cleaning['total_cost'] /
                                            cleaning['gross_revenue'].replace(0, np.nan))
    current_profit = cleaning['profit'].sum()
    results = []
    for limit in [10, 15, 20]:
        new_discount = cleaning['discount_pct'].clip(upper=limit)
        new_revenue = cleaning['gross_revenue'] * (1 - new_discount / 100)
        new_profit = new_revenue - cleaning['total_cost']
        results.append(dict(discount_limit=limit, current_profit=current_profit,
                            projected_revenue=new_revenue.sum(), projected_profit=new_profit.sum(),
                            profit_improvement=new_profit.sum() - current_profit,
                            loss_making_orders=(new_profit < 0).sum()))
    solutions = pd.DataFrame(results)
    display('Discount policy testing', solutions)

    # 6. Investigate remaining losses under the 10% cap
    cleaning['new_discount'] = cleaning['discount_pct'].clip(upper=10)
    cleaning['new_revenue'] = cleaning['gross_revenue'] * (1 - cleaning['new_discount'] / 100)
    cleaning['new_profit'] = cleaning['new_revenue'] - cleaning['total_cost']
    cleaning['product_cost'] = cleaning['quantity'] * cleaning['unit_cost']
    losses = cleaning[cleaning['new_profit'] < 0].copy()
    display('Remaining unprofitable orders', losses[['order_id', 'quantity', 'unit_price',
            'unit_cost', 'product_cost', 'shipping_cost', 'new_discount', 'new_revenue',
            'total_cost', 'new_profit', 'break_even_discount']])
    print(f'Remaining total loss: ${losses["new_profit"].sum():,.2f}')

    # Minimum break-even quantity assumes fixed shipping cost per order.
    losses['unit_contribution'] = losses['unit_price'] * (1 - losses['new_discount'] / 100) - losses['unit_cost']
    losses['minimum_quantity'] = np.ceil(losses['shipping_cost'] /
                                        losses['unit_contribution'].where(losses['unit_contribution'] > 0))
    losses['additional_items'] = (losses['minimum_quantity'] - losses['quantity']).clip(lower=0)
    display('Minimum order quantity', losses[['order_id', 'quantity', 'shipping_cost',
            'new_profit', 'minimum_quantity', 'additional_items']])

    # 7. Save charts and analysis outputs
    output = root / 'outputs'
    output.mkdir(exist_ok=True)
    for metric in ['revenue', 'profit']:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(category['product_category'], category[metric])
        ax.set(title=f'{metric.title()} by Product Category', xlabel='Product Category',
               ylabel=f'{metric.title()} ($)')
        ax.tick_params(axis='x', labelrotation=45)
        fig.tight_layout()
        fig.savefig(output / f'{metric}_by_category.png', dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(monthly['order_month'], monthly['profit'], marker='o')
    ax.set(title='Monthly Profit Trend', xlabel='Month', ylabel='Profit ($)')
    ax.tick_params(axis='x', labelrotation=45)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output / 'monthly_profit.png', dpi=150)
    plt.close(fig)

    file.to_csv(output / 'sales_analysis_output.csv', index=False)
    with pd.ExcelWriter(output / 'Sales_Profitability_Dashboard.xlsx', engine='openpyxl') as writer:
        for name, table in [('Sales Data', file), ('Monthly Analysis', monthly),
                            ('Product Analysis', category), ('Customer Analysis', segment),
                            ('Discount Analysis', discount), ('Solution Testing', solutions)]:
            table.to_excel(writer, sheet_name=name, index=False)
    print(f'\nAnalysis completed. Files saved to {output}')


if __name__ == '__main__':
    main()
